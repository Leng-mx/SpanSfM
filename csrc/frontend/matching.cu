// Exact mutual RootSIFT matching on Ampere+. One warp owns a 32x32
// descriptor tile. Emit just two distances per row/column of each tile.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <vector>

using U = unsigned int;
static constexpr U dead = ~0u;
struct Two {
    U x = dead, y = dead;
    __device__ void offer(U z) {
        y = min(y, max(x, z));
        x = min(x, z);
    }
    __device__ void merge(Two q) {
        y = min(min(y, q.y), max(q.x, x));
        x = min(q.x, x);
    }
    __device__ void combine(int i) {
        Two q{__shfl_xor_sync(dead, x, i), __shfl_xor_sync(dead, y, i)};
        merge(q);
    }
};

// Permute once to match the register fragments of mma.sync.m16n8k32.
// Each of the 32 lanes reads one word for 8 descriptors in parallel.
__global__ void pack(const U *f, const int *sizes, int cap, int pitch, int n, U *words, int *norms) {
    int id = (blockIdx.x * blockDim.x + threadIdx.x) / 32, t = threadIdx.x % 32;
    if (id >= pitch * n)
        return;
    int frame = id / pitch, j = id % pitch;
    bool good = j < sizes[frame];
    U word = good ? f[(frame * cap + j) * 32 + t] : 0;
    words[(id / 8) * 256 + (t / 4) * 32 + 4 * (id % 8) + t % 4] = word;
    int norm = __dp4a(int(word), int(word), 0);
    for (int i = 16; i > 0; i >>= 1)
        norm += __shfl_xor_sync(dead, norm, i);
    if (!t)
        norms[id] = good ? norm : 0;
}

__device__ __forceinline__ void dot(int *s, U a0, U a1, U a2, U a3, U b0, U b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+r"(s[0]), "+r"(s[1]), "+r"(s[2]), "+r"(s[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void tiles(const U *__restrict__ words, const int *__restrict__ norms,
                      const int *__restrict__ sizes, const int2 *links, int pitch, int cap, int steps,
                      int count, Two *__restrict__ best) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, t = threadIdx.x % 32;
    int k = warp / (steps * steps);
    if (k >= count)
        return;
    int2 pair = links[k];
    int ai = (warp / steps) % steps, bj = warp % steps;
    int a = pair.x * pitch + ai * 32, b = pair.y * pitch + bj * 32;
    int na = min(cap, sizes[pair.x]) - ai * 32, nb = min(cap, sizes[pair.y]) - bj * 32;
    int w = steps * 32;
    Two *row = best + (2 * k * steps + bj) * w + ai * 32;
    Two *col = best + ((2 * k + 1) * steps + ai) * w + bj * 32;
    if (na <= 0 || nb <= 0) {
        row[t] = Two{};
        col[t] = Two{};
        return;
    }
    int acc[2][4][4] = {};
#pragma unroll
    for (int r = 0; r < 4; r++) {
        U av[4][2], bv[4][2];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int offset = j * 256 + 64 * r + t;
            av[j][0] = words[a * 32 + offset];
            av[j][1] = words[a * 32 + offset + 32];
            bv[j][0] = words[b * 32 + offset];
            bv[j][1] = words[b * 32 + offset + 32];
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                dot(acc[i][j], av[i * 2][0], av[i * 2 + 1][0], av[i * 2][1], av[i * 2 + 1][1], bv[j][0],
                    bv[j][1]);
            }
        }
    }
    Two rb[4], cb[8];
// The lower 10 bits break ties by descriptor index exactly like the host.
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int x = i * 8 + t / 4;
        int norm = norms[a + x];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int y = (j / 2) * 8 + (t % 4) * 2 + j % 2;
            int prod = acc[i / 2][j / 2][2 * (i % 2) + j % 2];
            U d = U(norm + norms[b + y] - 2 * prod) << 10;
            rb[i].offer(y < nb ? d + U(bj * 32 + y) : dead);
            cb[j].offer(x < na ? d + U(ai * 32 + x) : dead);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        rb[i].combine(1);
        rb[i].combine(2);
        if (t % 4 == 0)
            row[i * 8 + t / 4] = rb[i];
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        cb[j].combine(4);
        cb[j].combine(8);
        cb[j].combine(16);
        if (t < 4)
            col[(j / 2) * 8 + (t % 4) * 2 + j % 2] = cb[j];
    }
}

template <int threads, bool coarse>
__global__ void reduce(const int2 *links, const int *sizes, const Two *best, int steps, int cap,
                       int limit, float ratio, int n, int *counts, float3 *out) {
    int k = blockIdx.x, t = threadIdx.x, lane = t % 32, g = t / 32;
    int2 pair = links[k];
    int na = min(sizes[pair.x], limit), nb = min(sizes[pair.y], limit);
    int w = steps * 32;
    __shared__ uint2 back[threads];
    __shared__ int partial[threads / 32];
    Two r, c;
    if (t < w) {
        for (int i = 0; i < steps; ++i) {
            r.merge(best[(2 * k * steps + i) * w + t]);
            c.merge(best[((2 * k + 1) * steps + i) * w + t]);
        }
    }
    back[t] = make_uint2(c.x & 1023, c.y >> 10);
    __syncthreads();
    int j = r.x & 1023;
    bool ok = na >= 2 && nb >= 2 && t < na && j < nb && back[j].x == t;
    float dist = 1e10f;
    if (ok) {
        U second = min(r.y >> 10, back[j].y);
        if (second > 0)
            dist = sqrtf(float(r.x >> 10) / float(second));
    }
    U good = __ballot_sync(dead, dist <= ratio);
    int value = __popc(good);
    if (coarse)
        value += 2 * __popc(__ballot_sync(dead, dist < .74f));
    if (lane == 0)
        partial[g] = value;
    __syncthreads();
    int prefix = 0;
#pragma unroll
    for (int z = 0; z < threads / 32; z++)
        if (z < g)
            prefix += partial[z];
    if (t == threads - 1) {
        int total = value + prefix;
        if (coarse)
            counts[n * pair.x + pair.y] = counts[n * pair.y + pair.x] = total;
        else
            counts[k] = total;
    }
    if (!coarse && dist <= ratio) {
        int h = prefix + __popc(good & ((1u << lane) - 1u));
        out[k * cap + h] = make_float3(float(pair.x * cap + t), float(pair.y * cap + j), dist);
    }
}

struct Buffers {
    cudaStream_t stream = nullptr;
    U *words = nullptr;
    int *norms = nullptr, *sizes = nullptr, *counts = nullptr;
    int2 *links = nullptr;
    Two *best = nullptr;
    float3 *out = nullptr;
    int n = 0, cap = 0, pitch = 0;
    size_t word_capacity = 0, packed = 0, frames = 0, scratch = 0, edges = 0, pairs = 0, values = 0;
    ~Buffers() {
        cudaFree(words);
        cudaFree(norms);
        cudaFree(sizes);
        cudaFree(links);
        cudaFree(best);
        cudaFree(out);
        cudaFree(counts);
        if (stream)
            cudaStreamDestroy(stream);
    }
};
static thread_local char message[512];
#define CHECK(stmt)                                                                                     \
    do {                                                                                                \
        cudaError_t err = (stmt);                                                                       \
        if (err != cudaSuccess) {                                                                       \
            snprintf(message, sizeof(message), "match.cu:%d %s", __LINE__, cudaGetErrorString(err));    \
            return message;                                                                             \
        }                                                                                               \
    } while (0)
template <class T> static cudaError_t reserve(T *&p, size_t &room, size_t size) {
    if (room >= size)
        return cudaSuccess;
    if (p) {
        auto err = cudaFree(p);
        if (err)
            return err;
    }
    p = nullptr;
    room = 0;
    auto err = cudaMalloc(&p, size * sizeof(T));
    if (err == cudaSuccess)
        room = size;
    return err;
}
extern "C" const char *open_matcher(Buffers **out, int device, char *name) {
    CHECK(cudaSetDevice(device));
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, device));
    if (prop.major < 8)
        return "Requires NVIDIA SM 80+ (Ampere or newer)";
    snprintf(name, 256, "%s", prop.name);
    Buffers *b = new Buffers();
    *out = b;
    CHECK(cudaStreamCreateWithFlags(&b->stream, cudaStreamNonBlocking));
    return nullptr;
}
extern "C" void close_matcher(Buffers *b) { delete b; }
extern "C" size_t matcher_bytes(Buffers *b) {
    return b->word_capacity * 4 + b->packed * 4 + b->frames * 4 + b->pairs * 8 + b->scratch * 8 +
           b->edges * 12 + b->values * 4;
}
extern "C" const char *set_descriptors(Buffers *b, const U *host, const int *size, int n, int cap) {
    b->n = n;
    b->cap = cap;
    b->pitch = (cap + 31) / 32 * 32;
    int total = n * b->pitch;
    CHECK(reserve(b->words, b->word_capacity, total * 32));
    CHECK(reserve(b->norms, b->packed, total));
    CHECK(reserve(b->sizes, b->frames, n));
    CHECK(reserve(b->best, b->scratch, size_t(n) * cap * 16));
    CHECK(cudaMemcpyAsync(b->best, host, size_t(n) * cap * 128, cudaMemcpyHostToDevice, b->stream));
    CHECK(cudaMemcpyAsync(b->sizes, size, n * 4, cudaMemcpyHostToDevice, b->stream));
    pack<<<(total + 7) / 8, 256, 0, b->stream>>>((U *)b->best, b->sizes, cap, b->pitch, n, b->words,
                                                 b->norms);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(b->stream));
    return nullptr;
}

template <int threads>
static void dispatch(Buffers *b, int offset, int count, int steps, int limit, float ratio, bool coarse) {
    int2 *links = b->links + offset;
    if (coarse)
        reduce<threads, true><<<count, threads, 0, b->stream>>>(links, b->sizes, b->best, steps, b->cap,
                                                                limit, ratio, b->n, b->counts, nullptr);
    else
        reduce<threads, false><<<count, threads, 0, b->stream>>>(links, b->sizes, b->best, steps, b->cap,
                                                                 limit, ratio, b->n, b->counts + offset,
                                                                 b->out + offset * b->cap);
}
extern "C" const char *match_pairs(Buffers *b, const int2 *links, int count, int sample, float ratio,
                                   int *counts, float3 *out) {
    if (!count)
        return nullptr;
    bool coarse = sample > 0;
    int limit = coarse ? std::min(b->cap, sample) : b->cap;
    int steps = (limit + 31) / 32;
    int stride = steps * steps * 64;
    int batch = std::min(count, (16 * 1024 * 1024) / stride);
    int len = coarse ? b->n * b->n : count;
    CHECK(reserve(b->links, b->pairs, count));
    CHECK(reserve(b->counts, b->values, len));
    CHECK(reserve(b->best, b->scratch, size_t(batch) * stride));
    if (!coarse)
        CHECK(reserve(b->out, b->edges, size_t(count) * b->cap));
    if (coarse)
        CHECK(cudaMemsetAsync(b->counts, 0, size_t(len) * 4, b->stream));
    CHECK(cudaMemcpyAsync(b->links, links, size_t(count) * 8, cudaMemcpyHostToDevice, b->stream));
    for (int p = 0; p < count; p += batch) {
        int m = std::min(count - p, batch);
        int warps = m * steps * steps;
        tiles<<<(warps + 3) / 4, 128, 0, b->stream>>>(b->words, b->norms, b->sizes, b->links + p,
                                                      b->pitch, limit, steps, m, b->best);
        CHECK(cudaGetLastError());
        if (steps <= 2)
            dispatch<64>(b, p, m, steps, limit, ratio, coarse);
        else if (steps <= 4)
            dispatch<128>(b, p, m, steps, limit, ratio, coarse);
        else if (steps <= 8)
            dispatch<256>(b, p, m, steps, limit, ratio, coarse);
        else if (steps <= 16)
            dispatch<512>(b, p, m, steps, limit, ratio, coarse);
        else
            dispatch<1024>(b, p, m, steps, limit, ratio, coarse);
        CHECK(cudaGetLastError());
    }
    CHECK(cudaMemcpyAsync(counts, b->counts, size_t(len) * 4, cudaMemcpyDeviceToHost, b->stream));
    if (!coarse)
        CHECK(cudaMemcpyAsync(out, b->out, size_t(count) * b->cap * sizeof(float3),
                              cudaMemcpyDeviceToHost, b->stream));
    CHECK(cudaStreamSynchronize(b->stream));
    return nullptr;
}
