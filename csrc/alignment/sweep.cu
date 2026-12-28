// Sparse calibrated plane sweep. One warp searches an inverse-depth interval at
// each grid sample; neighboring views vote on the same candidate 3D point.
#include <algorithm>
#include <cuda_runtime.h>

// Two columns keep the pitch2D texture height within the hardware limit
// for long image sequences. Allocate ceil(N/2) * H * align(2*W, 32) floats.
constexpr int cols = 2;
__host__ __device__ constexpr int row_pitch(int w) { return (cols * w + 31) & ~31; }
__host__ __device__ constexpr int rows(int n) { return (n + cols - 1) / cols; }

#include "atlas.cuh"

struct Camera {
    // H = K R_j R_i^T K^-1. delta = K (t_j - R_j R_i^T t_i).
    float h[12];
    float view;
};

__global__ void grayscale(const unsigned char *src, float *dst, int w, int h, int n) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    int f = blockIdx.z, wh = w * h;
    if (x >= w || y >= h)
        return;
    // Source is an antialiased image level on the quarter-resolution grid.
    size_t k = x + w * y + size_t(3) * f * wh;
    dst[(size_t(f / cols) * h + y) * row_pitch(w) + (f % cols) * w + x] =
        .25f * (src[k] + 2.f * src[k + wh] + src[k + 2 * wh]);
}
struct Patch {
    float p[9], sum, var;
    __device__ void sample(cudaTextureObject_t tex, float x, float y) {
        float a = 0, b = 0;
#pragma unroll
        for (int i = 0; i < 9; i++) {
            float s = tex2D<float>(tex, x + (i % 3 - 1), y + (i / 3 - 1));
            p[i] = s;
            a += s;
            b += s * s;
        }
        sum = a;
        var = fmaxf(0, b - a * a * (1.f / 9));
    }
};
__device__ __forceinline__ float ncc(Patch &ref, cudaTextureObject_t tex, float x, float y) {
    float sd = 0, sq = 0, ab = 0;
#pragma unroll
    for (int i = 0; i < 9; i++) {
        float d = tex2D<float>(tex, x + (i % 3 - 1), y + (i / 3 - 1));
        sd += d;
        sq += d * d;
        ab += d * ref.p[i];
    }
    float corr = (ab - ref.sum * sd * (1.f / 9)) *
                 rsqrtf((ref.var + 16) * (fmaxf(0, sq - sd * sd * (1.f / 9)) + 16));
    return corr - .0014f * fabsf(sd - ref.sum);
}
struct Candidate {
    float score, z;
    __device__ void best(float s, float q) {
        if (s > score || (s == score && q < z)) {
            score = s;
            z = q;
        }
    }
    __device__ void reduce() {
#pragma unroll
        for (int i = 16; i; i /= 2)
            best(__shfl_xor_sync(0xffffffff, score, i), __shfl_xor_sync(0xffffffff, z, i));
    }
};
template <int V>
__global__ void search(const Camera *views, Atlas tex, int w, int h, int gx, int gy, float lo,
                       float range, int steps, float *out) {
    int l = threadIdx.x & 31;
    int col = blockIdx.x * 4 + threadIdx.x / 32, row = blockIdx.y, f = blockIdx.z;
    if (col >= gx)
        return;
    float x = (col + .5f) * w / gx, y = (row + .5f) * h / gy;
    auto dst = out + 4 * ((f * gy + row) * gx + col);
    Patch a;
    a.sample(tex.get(f), x + (f % cols) * w, y + tex.row(f) * h);
    float3 p[V], d[V];
    int v[V];
#pragma unroll
    for (int j = 0; j < V; ++j) {
        auto &cam = views[f * (V + 1) + j];
        float *u = (float *)cam.h;
        p[j] = make_float3(u[0] * x + u[1] * y + u[2], u[4] * x + u[5] * y + u[6],
                           u[8] * x + u[9] * y + u[10]);
        d[j] = make_float3(u[3], u[7], u[11]);
        v[j] = (int)cam.view;
    }
    Candidate best = {-5, 0};
    for (int k = l; k < steps; k += 32) {
        float z = lo + (k + .5f) * range / steps;
        float sum = 0, worst = 4;
#pragma unroll
        for (int j = 0; j < V; j++) {
            float q = p[j].z + d[j].z * z;
            float tx = (p[j].x + d[j].x * z) / q, ty = (p[j].y + d[j].y * z) / q;
            float sim = -1;
            if (tx > 1.5f && tx < w - 1.5f && ty > 1.5f && ty < h - 1.5f && q > .05f)
                sim = ncc(a, tex.get(v[j]), tx + (v[j] % cols) * w, ty + tex.row(v[j]) * h);
            sim = fmaxf(-1, sim);
            sum += sim;
            worst = fminf(worst, sim);
        }
        float score = V == 2 ? sum * .5f : (sum - worst * .8f) / (V - .8f);
        best.best(score, z);
    }
    best.reduce();
    // Subdivide two adjacent intervals at the winning label.
    if (l < 9) {
        float z = fmaxf(lo, best.z + (l - 4) * range / (4 * steps));
        float sum = 0, worst = 4;
#pragma unroll
        for (int j = 0; j < V; ++j) {
            float q = p[j].z + d[j].z * z;
            float tx = (p[j].x + d[j].x * z) / q, ty = (p[j].y + d[j].y * z) / q;
            float sim = -1;
            if (tx > 1.5f && tx < w - 1.5f && ty > 1.5f && ty < h - 1.5f && q > .05f)
                sim = ncc(a, tex.get(v[j]), tx + (v[j] % cols) * w, ty + tex.row(v[j]) * h);
            sim = fmaxf(-1, sim);
            sum += sim;
            worst = fminf(worst, sim);
        }
        best.best(V == 2 ? sum * .5f : (sum - worst * .8f) / (V - .8f), z);
    }
    best.reduce();
    if (!l) {
        auto u = views[f * (V + 1) + V].h;
#pragma unroll
        for (int i = 0; i < 3; i++)
            dst[i] = (u[i * 4] * x + u[i * 4 + 1] * y + u[i * 4 + 2]) / best.z + u[i * 4 + 3];
        dst[3] = best.score - .03f * expf(-a.var / 400.f);
    }
}
#define TRY(expr)                                                                                       \
    do {                                                                                                \
        auto err = (expr);                                                                              \
        if (err != cudaSuccess)                                                                         \
            return cudaGetErrorString(err);                                                             \
    } while (0)
extern "C" const char *plane_sweep(const unsigned char *low, float *gray, const Camera *cams, int w,
                                   int h, int n, int gx, int gy, int neighbors, float near_inv,
                                   float far_inv, int steps, float *out, cudaStream_t stream) {
    cudaTextureDesc desc{};
    desc.filterMode = cudaFilterModeLinear;
    desc.readMode = cudaReadModeElementType;
    desc.addressMode[0] = desc.addressMode[1] = cudaAddressModeClamp;
    cudaResourceDesc r{};
    r.resType = cudaResourceTypePitch2D;
    r.res.pitch2D.devPtr = gray;
    r.res.pitch2D.desc = cudaCreateChannelDesc<float>();
    r.res.pitch2D.width = cols * w;
    r.res.pitch2D.height = h * rows(n);
    r.res.pitch2D.pitchInBytes = row_pitch(w) * sizeof(float);
    Atlas tex;
    TRY(tex.create(r, desc, h));
    grayscale<<<dim3((w + 31) / 32, (h + 7) / 8, n), dim3(32, 8), 0, stream>>>(low, gray, w, h, n);
    dim3 grid((gx + 3) / 4, gy, n);
    if (neighbors == 2)
        search<2>
            <<<grid, 128, 0, stream>>>(cams, tex, w, h, gx, gy, far_inv, near_inv - far_inv, steps, out);
    else
        search<3>
            <<<grid, 128, 0, stream>>>(cams, tex, w, h, gx, gy, far_inv, near_inv - far_inv, steps, out);
    auto status = cudaStreamSynchronize(stream);
    TRY(tex.release());
    TRY(status);
    return nullptr;
}

// For integer 2x/4x reduction, the antialiased bilinear filter is a triangular
// kernel with half-integer centers. Renormalize at the four image boundaries.
template <int S> __global__ void shrink(const unsigned char *src, unsigned char *dst, int w, int h) {
    int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 8 + threadIdx.y;
    if (x >= w / S || y >= h / S)
        return;
    src += size_t(blockIdx.z) * w * h;
    int sum = 0, weight = 0;
#pragma unroll
    for (int j = 0; j < 2 * S; j++) {
        int v = y * S - S / 2 + j;
        if (v < 0 || v >= h)
            continue;
        int wy = 2 * S - abs(2 * j + 1 - 2 * S);
#pragma unroll
        for (int k = 0; k < 2 * S; k++) {
            int u = x * S - S / 2 + k;
            if (u < 0 || u >= w)
                continue;
            int ww = (2 * S - abs(2 * k + 1 - 2 * S)) * wy;
            sum += ww * src[v * w + u];
            weight += ww;
        }
    }
    dst[(size_t(blockIdx.z) * (h / S) + y) * (w / S) + x] = (sum + weight / 2) / weight;
}
extern "C" const char *shrink_level(const unsigned char *src, unsigned char *dst, int w, int h, int n,
                                    int s, cudaStream_t stream) {
    if ((s != 4 && s != 2) || w % s || h % s || n > 65535)
        return "Unsupported shape";
    dim3 grid((w / s + 31) / 32, (h / s + 7) / 8, n), block(32, 8);
    if (s == 4)
        shrink<4><<<grid, block, 0, stream>>>(src, dst, w, h);
    else
        shrink<2><<<grid, block, 0, stream>>>(src, dst, w, h);
    TRY(cudaGetLastError());
    return nullptr;
}
