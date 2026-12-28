// Estimate target displacement and local plane slant in the epipolar direction.
#include <cmath>
#include <cuda_runtime.h>
using U8 = unsigned char;
// Eight columns halve vertical extent. Each level needs
// ceil(N/8) * H * align(8*W, 128) bytes of scratch storage.
constexpr int cols = 8;
__host__ __device__ constexpr int rows(int n) { return (n + cols - 1) / cols; }

struct Job {
    float h[12]; // image transfer at arbitrary inverse depth
    float j;
};
struct Anchor {
    float u, v, d, i;
};
#include "atlas.cuh"

struct Level {
    Atlas tex;
    int w, h;
    __device__ float at(int i, float x, float y) const {
        return 255.f * tex2D<float>(tex.get(i), x + (i % cols) * w, y + tex.row(i) * h);
    }
};
__global__ void gray(const U8 *src, U8 *dst, int pitch, int w, int h) {
    int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 8 + threadIdx.y, i = blockIdx.z;
    if (x < w && y < h) {
        size_t wh = size_t(w) * h;
        src += (3 * i * wh + y * w + x);
        dst[(size_t(h) * (i / cols) + y) * pitch + w * (i % cols) + x] =
            (src[0] + 2 * src[wh] + src[2 * wh] + 2) / 4;
    }
}
__device__ __forceinline__ float sum(float v) {
#pragma unroll
    for (int k = 16; k > 0; k /= 2)
        v += __shfl_xor_sync(~0u, v, k);
    return v;
}
struct Projection {
    float x, y, tx, ty, ax, ay, bx, by, ex, ey;
    __device__ bool project(const Anchor &a, const float *H, float warp) {
        x = a.u;
        y = a.v;
        float z = H[8] * x + H[9] * y + H[10] + H[11] * a.d;
        tx = (H[0] * x + H[1] * y + H[2] + H[3] * a.d) / z;
        ty = (H[4] * x + H[5] * y + H[6] + H[7] * a.d) / z;
        ax = (H[0] - tx * H[8]) / z;
        ay = (H[1] - tx * H[9]) / z;
        bx = (H[4] - ty * H[8]) / z;
        by = (H[5] - ty * H[9]) / z;
        ex = H[3] - tx * H[11];
        ey = H[7] - ty * H[11];
        float r = rsqrtf(ex * ex + ey * ey + 1e-8f);
        ex *= r;
        ey *= r;
        ax = 1.f + (ax - 1) * warp;
        by = 1.f + (by - 1) * warp;
        ay *= warp;
        bx *= warp;
        return z > .5f && z < 1.7f;
    }
};
struct Tracking {
    float du = 0, dv = 0, sx = 0, sy = 0, rms = 9999.f, conf = 0, corr = 0;
    // One warp, 8 x 8 pixels. The linearization contains the two translations
    // and the two image derivatives of the inverse-depth plane. Eliminate the
    // latter with a damped 2x2 Schur block before solving the translations.
    template <bool slope>
    __device__ bool fit(const Level &A, int i, int j, const Projection &P, float scale, int iters,
                        float prior, float maxdisp) {
        int lane = threadIdx.x % 32;
        float x = P.x / scale, y = P.y / scale, u = P.tx / scale, v = P.ty / scale;
        float gap =
            5 * fmaxf(fabsf(P.ax) + fabsf(P.ay), fabsf(P.bx) + fabsf(P.by)) + maxdisp / scale + 3;
        if (x < 6 || y < 6 || x > A.w - 6 || y > A.h - 6 || u < gap || v < gap || u > A.w - gap ||
            v > A.h - gap)
            return false;
        float val[2], dx = lane % 8 - 3.5f, dy = lane / 8 - 3.5f;
        float av = 0, aa = 0;
#pragma unroll
        for (int t = 0; t < 2; t++) {
            float l = A.at(i, x + dx, y + dy + 4 * t);
            val[t] = l;
            av += l;
            aa += l * l;
        }
        av = sum(av) / 64;
        aa = sum(aa) - av * av * 64;
        if (aa < 64 * 9.f)
            return false;
        float dx0 = du / scale, dy0 = dv / scale;
        for (int it = 0; it < iters; it++) {
            float m00 = 0, m01 = 0, m11 = 0, m02 = 0, m03 = 0, m12 = 0, m13 = 0, m22 = 0, m23 = 0,
                  m33 = 0;
#ifdef NORMALIZE_CONTRAST
            float la = 0, lb = 0, lc = 0, ld = 0;
#endif
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0, avg = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0, ss = 0,
                  ab = 0;
#pragma unroll
            for (int t = 0; t < 2; t++) {
                float Y = dy + 4 * t;
                float k = sx * dx + sy * Y;
                float X1 = u + dx0 + P.ax * dx + P.ay * Y + P.ex * k;
                float Y1 = v + dy0 + P.bx * dx + P.by * Y + P.ey * k;
                float b = A.at(j, X1, Y1);
                float gx = .5f * (A.at(j, X1 + 1, Y1) - A.at(j, X1 - 1, Y1));
                float gy = .5f * (A.at(j, X1, Y1 + 1) - A.at(j, X1, Y1 - 1));
                float e = val[t] - b;
                avg += e;
                ss += e * e;
                ab += (val[t] - av) * e;
#ifdef NORMALIZE_CONTRAST
                la += gx * (val[t] - av);
                lb += gy * (val[t] - av);
#endif
                c0 += gx;
                c1 += gy;
                b0 += gx * e;
                b1 += gy * e;
                m00 += gx * gx;
                m01 += gx * gy;
                m11 += gy * gy;
                if (slope) {
                    float gn = gx * P.ex + gy * P.ey;
                    float p = dx * gn, q = Y * gn;
#ifdef NORMALIZE_CONTRAST
                    lc += p * (val[t] - av);
                    ld += q * (val[t] - av);
#endif
                    c2 += p;
                    c3 += q;
                    b2 += p * e;
                    b3 += q * e;
                    m02 += gx * p;
                    m03 += gx * q;
                    m12 += gy * p;
                    m13 += gy * q;
                    m22 += p * p;
                    m23 += p * q;
                    m33 += q * q;
                }
            }
            avg = sum(avg) / 64;
            c0 = sum(c0);
            c1 = sum(c1);
            b0 = sum(b0) - avg * c0;
            b1 = sum(b1) - avg * c1;
            m00 = sum(m00) - c0 * c0 / 64;
            m01 = sum(m01) - c0 * c1 / 64;
            m11 = sum(m11) - c1 * c1 / 64;
            ss = fmaxf(0, sum(ss) - avg * avg * 64);
            ab = sum(ab);
            rms = ss / 64;
            corr = (aa - ab) * rsqrtf(aa * fmaxf(1.f, aa + ss - 2 * ab));
#ifdef NORMALIZE_CONTRAST
            la = sum(la);
            lb = sum(lb);
            float ia = 1.f / (aa + 64.f);
            b0 -= la * ab * ia;
            b1 -= lb * ab * ia;
            m00 -= la * la * ia;
            m01 -= la * lb * ia;
            m11 -= lb * lb * ia;
#endif
            float u0 = 0, u1 = 0, v00 = 0, v01 = 0, v10 = 0, v11 = 0;
            if (slope) {
                float l = prior * (m00 + m11) + 32.f;
                c2 = sum(c2);
                c3 = sum(c3);
                b2 = sum(b2) - avg * c2 - l * sx;
                b3 = sum(b3) - avg * c3 - l * sy;
                m22 = sum(m22) - c2 * c2 / 64 + l;
                m23 = sum(m23) - c2 * c3 / 64;
                m33 = sum(m33) - c3 * c3 / 64 + l;
                m02 = sum(m02) - c0 * c2 / 64;
                m03 = sum(m03) - c0 * c3 / 64;
                m12 = sum(m12) - c1 * c2 / 64;
                m13 = sum(m13) - c1 * c3 / 64;
#ifdef NORMALIZE_CONTRAST
                lc = sum(lc);
                ld = sum(ld);
                b2 -= lc * ab * ia;
                b3 -= ld * ab * ia;
                m22 -= lc * lc * ia;
                m23 -= lc * ld * ia;
                m33 -= ld * ld * ia;
                m02 -= la * lc * ia;
                m03 -= la * ld * ia;
                m12 -= lb * lc * ia;
                m13 -= lb * ld * ia;
#endif
                float inv = 1.f / (m22 * m33 - m23 * m23);
                u0 = (m33 * b2 - m23 * b3) * inv;
                u1 = (m22 * b3 - m23 * b2) * inv;
                v00 = (m33 * m02 - m23 * m03) * inv;
                v01 = (m22 * m03 - m23 * m02) * inv;
                v10 = (m33 * m12 - m23 * m13) * inv;
                v11 = (m22 * m13 - m23 * m12) * inv;
                b0 -= m02 * u0 + m03 * u1;
                b1 -= m12 * u0 + m13 * u1;
                m00 -= m02 * v00 + m03 * v01;
                m01 -= m02 * v10 + m03 * v11;
                m11 -= m12 * v10 + m13 * v11;
            }
            float det = m00 * m11 - m01 * m01;
            conf = det / (64 * (m00 + m11) + 1);
            if (!(conf > .7f))
                return false;
            float fx = (m11 * b0 - m01 * b1) / det, fy = (m00 * b1 - m01 * b0) / det;
            float ds = u0 - v00 * fx - v10 * fy, dt = u1 - v01 * fx - v11 * fy;
            dx0 += .81f * fx;
            dy0 += .81f * fy;
            sx += .8f * ds;
            sy += .8f * dt;
            if (!((dx0 * dx0 + dy0 * dy0) * scale * scale < maxdisp * maxdisp &&
                  sx * sx + sy * sy < .38f))
                return false;
            if (fx * fx + fy * fy + ds * ds + dt * dt < .00015f)
                break;
        }
        du = scale * dx0;
        dv = scale * dy0;
        return corr > .40f;
    }
};
template <bool slant>
#ifdef TARGET_LIST
__global__ void track(Level full, Level half, const Anchor *anchors, const Job *links,
                      const int *targets, int count, int m, int n,
#else
__global__ void track(Level full, Level half, const Anchor *anchors, const Job *links, int m, int n,
#endif
                      int iters, float prior, float warp, float4 *out) {
    int k = blockIdx.x * 4 + threadIdx.x / 32;
    if (k >= m * n)
        return;
    int lane = threadIdx.x % 32;
    if (!lane)
        out[k] = make_float4(-1, -1, 0, 0);
    Anchor a = anchors[k / n];
    int i = int(a.i);
#ifdef TARGET_LIST
    int j = targets[k];
    if (j < 0 || j == i)
        return;
    Job job = links[i * count + j];
#else
    Job job = links[i * n + k % n];
    int j = int(job.j);
#endif
    Projection P;
    if (!P.project(a, job.h, warp))
        return;
    Tracking w;
    if (iters > 0 && !w.fit<slant>(half, i, j, P, 2, iters, prior, 6.f))
        return;
    if (!w.fit<slant>(full, i, j, P, 1, 6, prior, 6.f))
        return;
    if (!lane)
        out[k] = make_float4(P.tx + w.du - .5f, P.ty + w.dv - .5f, w.corr, w.conf / (w.rms + 8.f));
}
#define TRY(x)                                                                                          \
    do {                                                                                                \
        cudaError_t s = (x);                                                                            \
        if (s != cudaSuccess)                                                                           \
            return cudaGetErrorString(s);                                                               \
    } while (0)
extern "C" const char *ties(const U8 *full, const U8 *half, U8 *tmp, int w, int h, int f,
                            const Anchor *a,
#ifdef TARGET_LIST
                            const Job *jobs, const int *targets, int m, int n, int iters, float prior,
                            float warp, float4 *out,
#else
                            const Job *jobs, int m, int n, int iters, float prior, float warp,
                            float4 *out,
#endif
                            cudaStream_t stream) {
    Level im[2];
    for (int l = 0; l < 2; l++) {
        int sW = w >> l, sH = h >> l;
        int pitch = (cols * sW + 127) & ~127;
        gray<<<dim3((sW + 31) / 32, (sH + 7) / 8, f), dim3(32, 8), 0, stream>>>(l ? half : full, tmp,
                                                                                pitch, sW, sH);
        TRY(cudaGetLastError());
        cudaTextureDesc t{};
        t.filterMode = cudaFilterModeLinear;
        t.readMode = cudaReadModeNormalizedFloat;
        t.addressMode[0] = t.addressMode[1] = cudaAddressModeClamp;
        cudaResourceDesc r{};
        r.resType = cudaResourceTypePitch2D;
        r.res.pitch2D.devPtr = tmp;
        r.res.pitch2D.desc = cudaCreateChannelDesc<U8>();
        r.res.pitch2D.width = sW * cols;
        r.res.pitch2D.height = sH * rows(f);
        r.res.pitch2D.pitchInBytes = pitch;
        im[l].w = sW;
        im[l].h = sH;
        TRY(im[l].tex.create(r, t, sH));
        tmp += size_t(pitch) * sH * rows(f);
    }
    if (prior < 0)
#ifdef TARGET_LIST
        track<false><<<(m * n + 3) / 4, 128, 0, stream>>>(im[0], im[1], a, jobs, targets, f, m, n, iters,
                                                          0, warp, out);
#else
        track<false>
            <<<(m * n + 3) / 4, 128, 0, stream>>>(im[0], im[1], a, jobs, m, n, iters, 0, warp, out);
#endif
    else
        track<true>
#ifdef TARGET_LIST
            <<<(m * n + 3) / 4, 128, 0, stream>>>(im[0], im[1], a, jobs, targets, f, m, n, iters, prior,
                                                  warp, out);
#else
            <<<(m * n + 3) / 4, 128, 0, stream>>>(im[0], im[1], a, jobs, m, n, iters, prior, warp, out);
#endif
    auto status = cudaStreamSynchronize(stream);
    for (auto l : im)
        TRY(l.tex.release());
    TRY(status);
    return nullptr;
}
