// Sparse tracking for calibrated bundle adjustment. One warp follows one patch.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <vector>
using U8 = unsigned char;
struct Match {
    int a, b;
    float x, y, u, v;
};

// The image pyramid already owns contiguous RGB planes. Convert them
// directly on device with the same Q15 rounding as OpenCV's BGR2GRAY.
__global__ void rgb_to_gray(const U8 *rgb, U8 *y, int pixels) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pixels)
        return;
    rgb += size_t(blockIdx.y) * pixels * 3 + p;
    y[size_t(blockIdx.y) * pixels + p] =
        (9798 * rgb[0] + 19235 * rgb[pixels] + 3735 * rgb[2 * pixels] + 16384) >> 15;
}

__global__ void half_image(const U8 *base, U8 *low, int w, int h) {
    int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 8 + threadIdx.y;
    if (x >= w / 2 || y >= h / 2)
        return;
    base += size_t(w) * h * blockIdx.z;
    int acc = 0;
    const int kernel[5] = {1, 4, 6, 4, 1};
#pragma unroll
    for (int dy = -2; dy <= 2; dy++)
#pragma unroll
        for (int dx = -2; dx <= 2; dx++) {
            int a = min(w - 1, max(0, 2 * x + dx)), b = min(h - 1, max(0, 2 * y + dy));
            acc += kernel[dy + 2] * kernel[dx + 2] * base[w * b + a];
        }
    low[(size_t(blockIdx.z) * h / 2 + y) * w / 2 + x] = U8((acc + 128) >> 8);
}

__device__ __forceinline__ float add(float x) {
#pragma unroll
    for (int i = 16; i > 0; i >>= 1)
        x += __shfl_xor_sync(~0u, x, i);
    return x;
}
__device__ __forceinline__ float interp(const U8 *q, int w, float x, float y) {
    float a = q[0] + x * (float(q[1]) - q[0]);
    float b = q[w] + x * (float(q[w + 1]) - q[w]);
    return a + (b - a) * y;
}

template <int radius>
__device__ bool follow(const U8 *src, const U8 *dst, int w, int h, float x, float y, float &u, float &v,
                       float &error) {
    constexpr int side = 2 * radius + 1, elems = (side * side + 31) / 32;
    if (!(x >= radius + 1 && y >= radius + 1 && x < w - radius - 2 && y < h - radius - 2))
        return false;
    int lane = threadIdx.x % 32;
    float val[elems], gx[elems], gy[elems];
    int offset[elems];
    float h00 = 0, h11 = 0, h01 = 0;
    int ix = int(x), iy = int(y);
    x -= ix;
    y -= iy;
#pragma unroll
    for (int k = 0; k < elems; k++) {
        int i = k * 32 + lane;
        bool active = i < side * side;
        offset[k] = active ? (i / side - radius) * w + i % side - radius : 0;
        const U8 *p = src + iy * w + ix + offset[k];
        val[k] = interp(p, w, x, y);
        float dx = (interp(p + 1, w, x, y) - interp(p - 1, w, x, y)) * .5f;
        float dy = (interp(p + w, w, x, y) - interp(p - w, w, x, y)) * .5f;
        gx[k] = active ? dx : 0;
        gy[k] = active ? dy : 0;
        h00 += gx[k] * gx[k];
        h11 += gy[k] * gy[k];
        h01 += gx[k] * gy[k];
    }
    h00 = add(h00);
    h11 = add(h11);
    h01 = add(h01);
    float det = h00 * h11 - h01 * h01;
    if (!(det > 1.e-4f * (h00 + h11)))
        return false;
    float prev_x = 0, prev_y = 0;
    for (int z = 0; z < 10; z++) {
        if (!(u >= radius && v >= radius && u < w - radius - 1 && v < h - radius - 1))
            return false;
        int i = int(u), j = int(v);
        float p = 0, q = 0, e = 0;
        const U8 *data = dst + j * w + i;
#pragma unroll
        for (int k = 0; k < elems; ++k) {
            float diff = val[k] - interp(data + offset[k], w, u - i, v - j);
            p += gx[k] * diff;
            q += gy[k] * diff;
            if (32 * k + lane < side * side)
                e += fabsf(diff);
        }
        p = add(p);
        q = add(q);
        error = add(e) / (side * side);
        float du = (h11 * p - h01 * q) / det, dv = (h00 * q - h01 * p) / det;
        u += du;
        v += dv;
        if (du * du + dv * dv < .000225f)
            break;
        if (fabsf(du + prev_x) < .02f && fabsf(dv + prev_y) < .02f) {
            u -= du * .5f;
            v -= dv * .5f;
            break;
        }
        prev_x = du;
        prev_y = dv;
    }
    return isfinite(u) && isfinite(v);
}
__device__ bool track(const U8 *base, const U8 *low, int w, int h, int a, int b, float x, float y,
                      float &u, float &v, float &error, bool coarse) {
    if (coarse) {
        float p = u * .5f, q = v * .5f;
        if (follow<5>(low + size_t(a) * w * h / 4, low + size_t(b) * w * h / 4, w / 2, h / 2, x * .5f,
                      y * .5f, p, q, error)) {
            u = p * 2;
            v = q * 2;
        }
    }
    return follow<5>(base + size_t(a) * w * h, base + size_t(b) * w * h, w, h, x, y, u, v, error);
}

__global__ void refine_lk(const U8 *base, const U8 *low, int w, int h, int n, const Match *jobs,
                          float2 *out, float gate, float back, bool coarse) {
    int k = blockIdx.x * 4 + threadIdx.x / 32;
    if (k >= n)
        return;
    Match m = jobs[k];
    float u = m.u, v = m.v, err = 0;
    bool good = track(base, low, w, h, m.a, m.b, m.x, m.y, u, v, err, coarse);
    good = good && err < gate && (u - m.u) * (u - m.u) + (v - m.v) * (v - m.v) < 36.f;
    if (good && back > 0) {
        float x = m.x, y = m.y;
        good = track(base, low, w, h, m.b, m.a, u, v, x, y, err, coarse) &&
               (x - m.x) * (x - m.x) + (y - m.y) * (y - m.y) < back * back;
    }
    if (threadIdx.x % 32 == 0)
        out[k] = good ? make_float2(u, v) : make_float2(-1, -1);
}
struct Tracker {
    U8 *gray = nullptr;
    Match *jobs = nullptr;
    float2 *dst = nullptr;
    int width = 0, height = 0, cap = 0;
    size_t total = 0;
    ~Tracker() {
        cudaFree(gray);
        cudaFree(jobs);
        cudaFree(dst);
    }
};
static thread_local Tracker buf;
#define CHECK(call)                                                                                     \
    do {                                                                                                \
        cudaError_t e = (call);                                                                         \
        if (e != cudaSuccess)                                                                           \
            return cudaGetErrorString(e);                                                               \
    } while (0)
static const char *pyramid(const U8 *data, int n, int w, int h, bool rgb) {
    if (!data || w % 2 || h % 2 || w < 24 || h < 24 || n < 1 || n > 65535 || w > 16384 || h > 16384)
        return "Invalid optical flow shape";
    size_t total = size_t(n) * w * h;
    if (buf.total < total) {
        CHECK(cudaFree(buf.gray));
        buf.gray = nullptr;
        buf.total = 0;
        CHECK(cudaMalloc(&buf.gray, size_t(total) * 5 / 4));
        buf.total = total;
    }
    buf.width = w;
    buf.height = h;
    if (rgb) {
        rgb_to_gray<<<dim3((w * h + 255) / 256, n), 256>>>(data, buf.gray, w * h);
        CHECK(cudaGetLastError());
    } else {
        CHECK(cudaMemcpy(buf.gray, data, total, cudaMemcpyHostToDevice));
    }
    half_image<<<dim3((w + 63) / 64, (h + 15) / 16, n), dim3(32, 8)>>>(buf.gray, buf.gray + buf.total, w,
                                                                       h);
    CHECK(cudaGetLastError());
    return nullptr;
}
extern "C" const char *upload(const U8 *host, int n, int w, int h) {
    return pyramid(host, n, w, h, false);
}
extern "C" const char *upload_rgb(const U8 *device, int n, int w, int h) {
    return pyramid(device, n, w, h, true);
}
extern "C" const char *align_patch(const Match *jobs, int n, float gate, float back, int coarse,
                                   float2 *dest) {
    if (!n)
        return nullptr;
    if (buf.cap < n) {
        CHECK(cudaFree(buf.jobs));
        CHECK(cudaFree(buf.dst));
        buf.jobs = nullptr;
        buf.dst = nullptr;
        buf.cap = 0;
        CHECK(cudaMalloc(&buf.jobs, n * sizeof(Match)));
        CHECK(cudaMalloc(&buf.dst, n * sizeof(float2)));
        buf.cap = n;
    }
    CHECK(cudaMemcpy(buf.jobs, jobs, n * sizeof(Match), cudaMemcpyHostToDevice));
    refine_lk<<<(n + 3) / 4, 128>>>(buf.gray, buf.gray + buf.total, buf.width, buf.height, n, buf.jobs,
                                    buf.dst, gate, back, coarse);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(dest, buf.dst, n * sizeof(float2), cudaMemcpyDeviceToHost));
    return nullptr;
}

// Visit each track once. Keep the nearest valid source for each new target
// camera so no landmark is counted twice in one image.
struct Candidate {
    Match job;
    double priority;
    int track;
};
extern "C" const char *extend(int n, int m, int l, const double *R, const double *t, const double *K,
                              const double *X, const int *ci, const int *pi, const double *uv, int allow,
                              const int *neighbors, int cap, float gate, float back, int coarse,
                              int *count, int *add_c, int *add_p, double *add_uv) {
    std::vector<int> prefix(m + 1), order(l);
    for (int i = 0; i < l; i++)
        prefix[pi[i]]++;
    for (int i = 1; i < m; ++i)
        prefix[i] += prefix[i - 1];
    prefix[m] = l;
    for (int i = l - 1; i >= 0; --i)
        order[--prefix[pi[i]]] = i;
    std::vector<double> centers(3 * n);
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < 3; ++k)
            for (int r = 0; r < 3; ++r)
                centers[3 * i + k] -= R[9 * i + 3 * r + k] * t[3 * i + r];
    }
    auto project = [&](int i, const double *x, double &px, double &py) {
        const double *A = R + 9 * i;
        double v[3];
        for (int r = 0; r < 3; ++r)
            v[r] = A[3 * r] * x[0] + A[3 * r + 1] * x[1] + A[3 * r + 2] * x[2] + t[3 * i + r];
        px = K[0] * v[0] / v[2] + K[2];
        py = K[4] * v[1] / v[2] + K[5];
        return v[2];
    };
    const int width = buf.width, height = buf.height;
    constexpr int workers = 6;
    std::vector<Candidate> pool[workers];
#pragma omp parallel for num_threads(workers) schedule(static)
    for (int slice = 0; slice < workers; ++slice) {
        auto &out = pool[slice];
        out.reserve(m * 8 / workers);
        std::vector<int> slot(n, -1), stamp(n, -1);
        for (int j = m * slice / workers; j < m * (slice + 1) / workers; ++j) {
            const double *x = X + 3 * j;
            for (int a = prefix[j]; a < prefix[j + 1]; ++a) {
                int i = ci[order[a]];
                stamp[i] = j;
                slot[i] = -1;
            }
            for (int a = prefix[j]; a < prefix[j + 1]; ++a) {
                int id = order[a], i = ci[id];
                double px, py;
                double z = project(i, x, px, py);
                double du = px - uv[id * 2], dv = py - uv[id * 2 + 1];
                double err = std::sqrt(du * du + dv * dv);
                if (!(z > 0 && err < 2.))
                    continue;
                for (int b = 0; b < allow; ++b) {
                    int dst = neighbors[i * allow + b];
                    if (stamp[dst] == j && slot[dst] < 0)
                        continue;
                    double gap = 0;
                    for (int r = 0; r < 3; ++r) {
                        double delta = centers[3 * dst + r] - centers[3 * i + r];
                        gap += delta * delta;
                    }
                    if (gap > .09 * z * z)
                        continue;
                    double u, v;
                    double zd = project(dst, x, u, v);
                    if (!(zd > .7 * z && zd < 1.3 * z && u > 16 && u < width - 16 && v > 16 &&
                          v < height - 16))
                        continue;
                    double weight = std::sqrt(gap) / z + .025 * err;
                    if (stamp[dst] != j) {
                        stamp[dst] = j;
                        slot[dst] = out.size();
                        out.push_back({});
                    } else if (out[slot[dst]].priority <= weight)
                        continue;
                    out[slot[dst]] =
                        Candidate{{i, dst, float(uv[id * 2]), float(uv[id * 2 + 1]), float(u), float(v)},
                                  weight,
                                  j};
                }
            }
        }
    }
    std::vector<Candidate> candidates;
    size_t total = 0;
    for (auto &part : pool)
        total += part.size();
    candidates.reserve(total);
    for (auto &part : pool)
        candidates.insert(candidates.end(), part.begin(), part.end());
    if (int(candidates.size()) > cap) {
        std::nth_element(candidates.begin(), candidates.begin() + cap, candidates.end(),
                         [](const Candidate &a, const Candidate &b) { return a.priority < b.priority; });
        candidates.resize(cap);
    }
    std::vector<Match> jobs(candidates.size());
    std::vector<float2> coords(candidates.size());
    for (size_t k = 0; k < candidates.size(); ++k)
        jobs[k] = candidates[k].job;
    if (auto error = align_patch(jobs.data(), jobs.size(), gate, back, coarse, coords.data()))
        return error;
    int ok = 0;
    for (size_t k = 0; k < coords.size(); ++k)
        if (coords[k].x >= 0) {
            add_c[ok] = jobs[k].b;
            add_p[ok] = candidates[k].track;
            add_uv[ok * 2] = coords[k].x;
            add_uv[ok * 2 + 1] = coords[k].y;
            ++ok;
        }
    *count = ok;
    return nullptr;
}
