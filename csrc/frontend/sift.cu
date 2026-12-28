// Batched Lowe SIFT for the two-layer calibrated image frontend. No external GPU libraries.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
using byte = uint8_t;

static constexpr int levels = 8;
struct Level {
    int w, h;
    float *g;
};
struct Pyramid {
    Level L[levels];
};
struct Key {
    float x, y, s, r, angle, idx;
};
__constant__ float coefficients[5][24];

__device__ __forceinline__ int reflect(int x, int n) {
    x = abs(x);
    // n >= 11 and radius <= 18. The largest tap can fold past both edges.
    return x < n ? x : abs(2 * n - x - 2);
}
__global__ void increase(const byte *im, float *first, int W, int H) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H)
        return;
    int id = blockIdx.z, u = min(W - 1, x + 1), v = min(H - 1, y + 1);
    im += id * W * H;
    int a = im[y * W + x], b = im[y * W + u], c = im[v * W + x], d = im[v * W + u];
    first += (id * W * H + y * W) * 4 + 2 * x;
    first[0] = a;
    first[1] = (a + b) * .5f;
    first[2 * W] = (a + c) * .5f;
    first[2 * W + 1] = (a + b + c + d) * .25f;
}

__global__ void shrink(const float *src, float *dst, int w, int h, int ow, int oh) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h)
        dst[(blockIdx.z * h + y) * w + x] = src[(blockIdx.z * oh + 2 * y) * ow + 2 * x];
}

template <int rad, int k, bool vert> __global__ void filter(const float *in, float *out, int w, int h) {
    constexpr int W = vert ? 32 : 128, H = vert ? 8 : 2;
    constexpr int tw = vert ? W : W + 2 * rad, th = vert ? H + 2 * rad : H;
    __shared__ float buf[tw * th];
    int sx = blockIdx.x * W, sy = blockIdx.y * H;
    const int t = threadIdx.x;
    in += blockIdx.z * w * h;
    for (int j = t; j < tw * th; j += W * H) {
        int u = sx + j % tw - (vert ? 0 : rad), v = sy + j / tw - (vert ? rad : 0);
        int xx = vert ? min(w - 1, u) : reflect(min(w + rad - 1, u), w);
        int yy = vert ? reflect(min(h + rad - 1, v), h) : min(h - 1, v);
        buf[j] = in[max(0, yy) * w + max(0, xx)];
    }
    __syncthreads();
    int x = t % W, y = t / W;
    if (x + sx >= w || y + sy >= h)
        return;
    constexpr int step = vert ? W : 1;
    float *mid = buf + y * tw + x + rad * step;
    float s = 0;
    if (vert) {
        s = mid[0] * coefficients[k][0];
#pragma unroll
        for (int j = 1; j <= rad; ++j)
            s = __fmaf_rn(coefficients[k][j], mid[-step * j] + mid[step * j], s);
    } else {
#pragma unroll
        for (int j = -rad; j <= rad; ++j)
            s = __fmaf_rn(coefficients[k][abs(j)], mid[j], s);
    }
    out[(blockIdx.z * h + sy + y) * w + sx + x] = s;
}

template <int R, int K> static void blur(const float *in, float *tmp, float *out, int w, int h, int n) {
    filter<R, K, false><<<dim3((w + 127) / 128, (h + 1) / 2, n), 256>>>(in, tmp, w, h);
    filter<R, K, true><<<dim3((w + 31) / 32, (h + 7) / 8, n), 256>>>(tmp, out, w, h);
}

__global__ void difference(const float *g, float *dog, int sz) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < 4 * sz)
        dog[j] = g[j + sz] - g[j];
}
__global__ void peaks(const float *dog, int w, int h, int n, int level, Key *points, int *used,
                      int cap) {
    const int x = blockIdx.x * 32 + threadIdx.x + 5, y = blockIdx.y * 8 + threadIdx.y + 5;
    if (x >= w - 5 || y >= h - 5)
        return;
    int b = blockIdx.z / 2, layer = 1 + blockIdx.z % 2, sz = w * h * n;
    const float *u = dog + sz * layer + (b * h + y) * w + x;
    const float sign = (*u > 0) ? 1.f : -1.f;
    const float v = sign * (*u);
    if (v <= 1.f || v < sign * u[-1] || v < sign * u[1])
        return;
    for (int j = -1; j <= 1; ++j)
        for (int k = -1; k <= 1; ++k) {
            const float *p = u + j * w + k * sz;
            if (sign * p[-1] > v || sign * p[1] > v || sign * p[0] > v)
                return;
        }
    int i = x, j = y;
    for (int iter = 0; iter < 5; ++iter) {
        float gx = (u[1] - u[-1]) * .5f;
        float gy = (u[w] - u[-w]) * .5f;
        float gz = (u[sz] - u[-sz]) * .5f;
        float a = u[1] + u[-1] - 2 * u[0], d = u[w] + u[-w] - 2 * u[0], f = u[sz] + u[-sz] - 2 * u[0];
        float bxy = (u[w + 1] - u[w - 1] - u[1 - w] + u[-w - 1]) * .25f;
        float c = (u[sz + 1] - u[sz - 1] - u[1 - sz] + u[-sz - 1]) * .25f;
        float e = (u[sz + w] - u[sz - w] - u[w - sz] + u[-sz - w]) * .25f;
        constexpr float unit = 1.f / 255.f;
        gx *= unit;
        gy *= unit;
        gz *= unit;
        a *= unit;
        bxy *= unit;
        c *= unit;
        d *= unit;
        e *= unit;
        f *= unit;
        float F = a * d - bxy * bxy;
        float inv = -1.f / (a * (d * f - e * e) - bxy * (bxy * f - e * c) + c * (bxy * e - d * c));
        float dx = (gx * (d * f - e * e) - bxy * (gy * f - e * gz) + c * (gy * e - d * gz)) * inv;
        float dy = (a * (gy * f - e * gz) - gx * (bxy * f - e * c) + c * (bxy * gz - gy * c)) * inv;
        float ds = (a * (d * gz - gy * e) - bxy * (bxy * gz - gy * c) + gx * (bxy * e - d * c)) * inv;
        float largest = fmaxf(fabsf(ds), fmaxf(fabsf(dx), fabsf(dy)));
        if (largest < .5f) {
            float response = fabsf(u[0] * unit + .5f * (gx * dx + gy * dy + gz * ds));
            if (!(response >= .009f && F > 0.f && (a + d) * (a + d) * 10.f < 121.f * F))
                return;
            int slot = atomicAdd(used + b, 1);
            if (slot < cap)
                points[b * cap + slot] =
                    Key{i + dx,   j + dy, 1.6f * float(exp2(double(.5f * (layer + ds)))),
                        response, 0.f,    float(level * 5 + layer)};
            return;
        }
        if (!(largest < 5000))
            return;
        i += __float2int_rn(dx);
        j += __float2int_rn(dy);
        layer += __float2int_rn(ds);
        if (i < 5 || j < 5 || i >= w - 5 || j >= h - 5 || layer < 1 || layer > 2)
            return;
        u = dog + sz * layer + (b * h + j) * w + i;
    }
}

// A seventh-order angular approximation keeps bins consistent across both stages.
__device__ __forceinline__ float degrees(float y, float x) {
    float a = fabsf(x), b = fabsf(y), z = fminf(a, b) / (fmaxf(a, b) + 1e-16f), zz = z * z;
    float ang = z * (57.2957795131f * .9997878413f +
                     zz * (-57.2957795131f * .3258083975f +
                           zz * (57.2957795131f * .1555786518f - 57.2957795131f * .0443265555f * zz)));
    if (b > a)
        ang = 90.f - ang;
    if (x < 0)
        ang = 180.f - ang;
    return y < 0 ? 360.f - ang : ang;
}
__global__ void orientations(Pyramid pyr, int n, int cap, int *count, const Key *inputs, int *nout,
                             Key *outputs) {
    int t = threadIdx.x, b = blockIdx.y, k = blockIdx.x;
    if (k >= count[b])
        return;
    Key pt = inputs[b * cap + k];
    const Level L = pyr.L[int(pt.idx) / 5];
    int w = L.w, h = L.h, x = __float2int_rn(pt.x), y = __float2int_rn(pt.y);
    const float *row = L.g + (int(pt.idx) % 5 * n + b) * w * h;
    __shared__ int hist[36];
    __shared__ float smooth[36];
    if (t < 36)
        hist[t] = 0;
    __syncthreads();
    int r = __float2int_rn(4.5f * pt.s), d = 2 * r + 1;
    for (int j = t; j < d * d; j += blockDim.x) {
        int u = j % d - r, v = j / d - r;
        if (x + u <= 0 || x + u >= w - 1 || y + v <= 0 || y + v >= h - 1)
            continue;
        const float *q = row + (y + v) * w + x + u;
        float dx = q[1] - q[-1], dy = q[-w] - q[w];
        int bin = __float2int_rn(.1f * degrees(dy, dx));
        float mag = sqrtf(dx * dx + dy * dy) * expf(-(u * u + v * v) / (4.5f * pt.s * pt.s));
        atomicAdd(hist + bin % 36, __float2int_rn(mag * 8192));
    }
    __syncthreads();
    if (t < 36)
        smooth[t] = (hist[(t + 34) % 36] + hist[(t + 2) % 36]) +
                    4.f * (hist[(t + 35) % 36] + hist[(t + 1) % 36]) + 6.f * hist[t];
    __syncthreads();
    if (t >= 36)
        return;
    float l = smooth[(t + 35) % 36], rgt = smooth[(t + 1) % 36], v = smooth[t];
    if (v <= l || v <= rgt)
        return;
    for (int u = 0; u < 36; ++u)
        if (v < .8f * smooth[u])
            return;
    float angle = (t + .5f * (l - rgt) / (l + rgt - 2 * v)) * 10.f;
    pt.angle = angle < 0 ? angle + 360.f : angle;
    int j = atomicAdd(nout + b, 1);
    if (j < cap)
        outputs[b * cap + j] = pt;
}

__device__ float sum128(float value, float *shared) {
    int t = threadIdx.x;
    shared[t] = value;
    __syncthreads();
#pragma unroll
    for (int p = 64; p >= 1; p /= 2) {
        if (t < p)
            shared[t] += shared[t + p];
        __syncthreads();
    }
    float sum = shared[0];
    __syncthreads();
    return sum;
}

__global__ void describe(Pyramid pyr, int n, int limit, const int *sizes, const Key *keys, byte *out) {
    int t = threadIdx.x, b = blockIdx.y, k = blockIdx.x;
    if (k >= sizes[b])
        return;
    Key pt = keys[b * limit + k];
    Level L = pyr.L[int(pt.idx) / 5];
    int w = L.w, h = L.h, x = __float2int_rn(pt.x), y = __float2int_rn(pt.y);
    const float *row = L.g + (int(pt.idx) % 5 * n + b) * w * h;
    float step = 3.f * pt.s;
    float sn, cs;
    sincosf(pt.angle * .01745329252f, &sn, &cs);
    sn /= step;
    cs /= step;
    __shared__ int hist[128];
    __shared__ float aux[128];
    hist[t] = 0;
    __syncthreads();
    int r = __float2int_rn(3.53553391f * step), d = 2 * r + 1;
    for (int j = t; j < d * d; j += 128) {
        int u = j % d - r, v = j / d - r;
        float a = u * cs - v * sn, bn = u * sn + v * cs;
        float col = a + 1.5f, rr = bn + 1.5f;
        if (col <= -1.f || rr <= -1.f || col >= 4 || rr >= 4 || x + u <= 0 || y + v <= 0 ||
            x + u >= w - 1 || y + v >= h - 1)
            continue;
        const float *q = row + (y + v) * w + x + u;
        float dx = q[1] - q[-1], dy = q[-w] - q[w];
        float mag = sqrtf(dx * dx + dy * dy) * expf(-.125f * (a * a + bn * bn)) * 32768.f;
        float z = (degrees(dy, dx) - pt.angle) / 45.f;
        int A = __float2int_rd(col), B = __float2int_rd(rr), D = __float2int_rd(z);
        col -= A;
        rr -= B;
        z -= D;
#pragma unroll
        for (int oy = 0; oy < 2; oy++) {
#pragma unroll
            for (int ox = 0; ox < 2; ox++) {
                if (unsigned(A + ox) >= 4 || unsigned(B + oy) >= 4)
                    continue;
                int *base = hist + ((B + oy) * 4 + A + ox) * 8;
                float weight = (oy ? rr : 1 - rr) * (ox ? col : 1 - col) * mag;
                atomicAdd(base + (D & 7), __float2int_rn((1 - z) * weight));
                atomicAdd(base + ((D + 1) & 7), __float2int_rn(z * weight));
            }
        }
    }
    __syncthreads();
    float v = hist[t] * (1.f / 32768.f);
    float bound = .2f * sqrtf(sum128(v * v, aux));
    v = fminf(v, bound);
    float norm = fmaxf(1e-12f, sqrtf(sum128(v * v, aux)));
    float quant = fminf(255.f, rintf(512.f * v / norm));
    float root = 360.f * sqrtf(quant / fmaxf(1.f, sum128(quant, aux)));
    out[(b * limit + k) * 128 + t] = byte(fminf(127.f, root + .5f));
}

#include <vector>
// Sort and remove duplicate extrema before selecting a fixed budget per image.
static bool before(const Key &a, const Key &b) {
    int m = 1 << (int(a.idx) / 5), n = 1 << (int(b.idx) / 5);
    if (a.x * m != b.x * n)
        return a.x * m < b.x * n;
    if (a.y * m != b.y * n)
        return a.y * m < b.y * n;
    if (a.s * m != b.s * n)
        return a.s * m > b.s * n;
    if (a.angle != b.angle)
        return a.angle > b.angle;
    return a.r > b.r;
}
static bool same(const Key &a, const Key &b) {
    return a.idx == b.idx && a.x == b.x && a.y == b.y && a.s == b.s && a.angle == b.angle;
}
struct Buffer {
    byte *ptr = nullptr;
    size_t offset = 0;
    template <class T> T *take(size_t n) {
        T *out = (T *)(ptr + offset);
        offset += (sizeof(T) * n + 255) & ~size_t(255);
        return out;
    }
    ~Buffer() {
        if (ptr)
            cudaFree(ptr);
    }
};
#define CHECK(x)                                                                                        \
    do {                                                                                                \
        cudaError_t rc = (x);                                                                           \
        if (rc != cudaSuccess)                                                                          \
            return cudaGetErrorString(rc);                                                              \
    } while (0)
extern "C" const char *sift_batch(const byte *gray, int n, int w, int h, int limit, int cap,
                                  const float *weights, int *sizes, Key *keys, byte *desc,
                                  size_t *used) {
    // Reuse allocation capacity, never image contents. The frontend binds one
    // device per process and invokes this function on the calling thread.
    static thread_local Buffer arena;
    static thread_local size_t capacity = 0;
    arena.offset = 0;
    int pixels = n * w * h;
    if (n < 1 || w < 16 || h < 16 || cap < limit || limit < 1)
        return "invalid shape";
    size_t total =
        size_t(pixels) * 212 + size_t(n) * cap * 2 * sizeof(Key) + size_t(n) * limit * 128 + 65536;
    if (total > (size_t(3) << 30))
        return "workspace exceeds 3 GiB";
    if (total > capacity) {
        if (arena.ptr)
            CHECK(cudaFree(arena.ptr));
        arena.ptr = nullptr;
        capacity = 0;
        CHECK(cudaMalloc(&arena.ptr, total));
        capacity = total;
    }
    *used = total;
    CHECK(cudaMemcpyToSymbol(coefficients, weights, 5 * 24 * sizeof(float)));
    byte *input = arena.take<byte>(pixels);
    CHECK(cudaMemcpy(input, gray, pixels, cudaMemcpyHostToDevice));
    auto first = arena.take<float>(pixels * 4);
    auto temp = arena.take<float>(pixels * 4);
    auto dog = arena.take<float>(pixels * 16);
    auto seeds = arena.take<Key>(n * cap);
    auto found = arena.take<Key>(n * cap);
    auto counts = arena.take<int>(n);
    auto nout = arena.take<int>(n);
    auto features = arena.take<byte>(n * limit * 128);
    CHECK(cudaMemset(counts, 0, 2 * ((n * 4 + 255) & ~255)));
    increase<<<dim3((w + 31) / 32, (h + 7) / 8, n), dim3(32, 8)>>>(input, first, w, h);
    Pyramid pyr{};
    for (int level = 0, W = w * 2, H = h * 2; level < levels && std::min(W, H) > 10;
         ++level, W /= 2, H /= 2) {
        int sz = W * H * n;
        float *g = arena.take<float>(5 * sz);
        if (arena.offset > total)
            return "out of workspace";
        pyr.L[level] = Level{W, H, g};
        if (level == 0)
            blur<5, 0>(first, temp, g, W, H, n);
        else {
            auto prev = pyr.L[level - 1];
            shrink<<<dim3((W + 31) / 32, (H + 7) / 8, n), dim3(32, 8)>>>(
                prev.g + 2 * prev.w * prev.h * n, g, W, H, prev.w, prev.h);
        }
        blur<7, 1>(g, temp, g + sz, W, H, n);
        blur<9, 2>(g + sz, temp, g + 2 * sz, W, H, n);
        blur<13, 3>(g + 2 * sz, temp, g + 3 * sz, W, H, n);
        blur<18, 4>(g + 3 * sz, temp, g + 4 * sz, W, H, n);
        difference<<<(4 * sz + 255) / 256, 256>>>(g, dog, sz);
        peaks<<<dim3((W + 21) / 32, (H - 3) / 8, n * 2), dim3(32, 8)>>>(dog, W, H, n, level, seeds,
                                                                        counts, cap);
    }
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(sizes, counts, sizeof(int) * n, cudaMemcpyDeviceToHost));
    int high = *std::max_element(sizes, sizes + n);
    if (high > cap)
        return "capacity";
    if (!high)
        return nullptr;
    orientations<<<dim3(high, n), 128>>>(pyr, n, cap, counts, seeds, nout, found);
    CHECK(cudaMemcpy(sizes, nout, sizeof(int) * n, cudaMemcpyDeviceToHost));
    high = *std::max_element(sizes, sizes + n);
    if (high > cap)
        return "capacity";
    if (!high)
        return nullptr;
    std::vector<Key> staging(high * n);
    CHECK(cudaMemcpy2D(staging.data(), sizeof(Key) * high, found, sizeof(Key) * cap, sizeof(Key) * high,
                       n, cudaMemcpyDeviceToHost));
#ifdef _OPENMP
#pragma omp parallel for num_threads(8) if (n >= 8) schedule(static)
#endif
    for (int i = 0; i < n; i++) {
        Key *a = staging.data() + high * i;
        std::sort(a, a + sizes[i], before);
        const int number = int(std::unique(a, a + sizes[i], same) - a);
        auto better = [](const Key &x, const Key &y) { return x.r > y.r; };
        if (number > limit)
            std::nth_element(a, a + limit - 1, a + number, better);
        sizes[i] = std::min(limit, number);
        std::stable_sort(a, a + sizes[i], better);
        std::copy(a, a + sizes[i], keys + i * limit);
    }
    CHECK(cudaMemcpy(counts, sizes, sizeof(int) * n, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(seeds, keys, sizeof(Key) * n * limit, cudaMemcpyHostToDevice));
    describe<<<dim3(limit, n), 128>>>(pyr, n, limit, counts, seeds, features);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(desc, features, n * limit * 128, cudaMemcpyDeviceToHost));
    return nullptr;
}
