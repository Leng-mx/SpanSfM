#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <algorithm>
struct Cam {
    float p[12];
};
__global__ void depth(int n, int m, const float4 *grid, const Cam *pre, float2 *z) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n * m)
        return;
    const auto &p = pre[j / m].p;
    float4 a = grid[j];
    z[j] = make_float2(p[8] * a.x + p[9] * a.y + p[10] * a.z + p[11], a.w);
}
// Reproject each depth into additional neighbor fields. Estimate the depth
// correction along the anchor ray, with compact robust weights.
__global__ void vote(int n, int w, int h, int k, const float2 *__restrict__ z,
                     const int *__restrict__ nn, const Cam *__restrict__ back,
                     const Cam *__restrict__ forward, float radius, float tol, float threshold,
                     float4 *__restrict__ out) {
    int a = blockIdx.y, m = w * h, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m)
        return;
    float2 s = z[a * m + j];
    if (s.y < threshold || s.x <= 0 || s.x > radius * 3.75f)
        return;
    float u = j % w + .5f, v = j / w + .5f;
    const auto &q = back[a].p;
    float x = q[0] * u + q[1] * v + q[2], y = q[4] * u + q[5] * v + q[6],
          b = q[8] * u + q[9] * v + q[10];
    float X = x * s.x + q[3], Y = y * s.x + q[7], Z = b * s.x + q[11];
    // Fit a scalar offset along the source ray. A unit prior keeps the
    // estimate close to its original depth when the other views are weak.
    float den = 1, delta = 0, conf = 0, free = 0, sp = 0;
    for (int l = 0; l < k; l++) {
        int c = nn[a * k + l];
        const auto &p = forward[c].p;
        float d = p[8] * X + p[9] * Y + p[10] * Z + p[11];
        if (d < .08f * radius)
            continue;
        float r = __frcp_rn(d);
        float U = (p[0] * X + p[1] * Y + p[2] * Z + p[3]) * r,
              V = (p[4] * X + p[5] * Y + p[6] * Z + p[7]) * r;
        if (U < .5f || U >= w - .5f || V < .5f || V >= h - .5f)
            continue;
        float2 t = z[c * m + int(V) * w + int(U)];
        if (t.y < .35f)
            continue;
        float diff = t.x - d;
        float e = diff * r / tol;
        // A deeper observed surface contradicts the candidate. A closer
        // surface may occlude it and provides no negative evidence.
        if (e > 1.5f) {
            free += t.y;
            continue;
        }
        if (fabsf(e) >= 1)
            continue;
        const auto &p2 = back[c].p;
        float A = X - p2[3], B = Y - p2[7], C = Z - p2[11];
        float ip = A * x + B * y + C * b;
        float sa = fmaxf(0, 1 - ip * ip / ((x * x + y * y + b * b) * (A * A + B * B + C * C)));
        // Derivative of target camera z with respect to source camera z.
        float cosz = p[8] * x + p[9] * y + p[10] * b;
        if (cosz < .32f || ip < 0)
            continue;
        float weight = t.y * (1 - e * e);
        den += weight * cosz * cosz;
        delta += weight * cosz * diff;
        conf += weight;
        // Attenuate support from almost parallel rays by squared sine.
        sp += weight * fminf(1, sa * 25.f);
    }
    out[a * m + j] = make_float4(s.x + delta / den, conf, free, sp);
}
extern "C" int estimate(int n, int w, int h, int k, const float4 *grid, const int *nn, const Cam *pre,
                        const Cam *back, const Cam *forward, float radius, float tol, float threshold,
                        float2 *z, float4 *output, cudaStream_t stream) {
    int m = w * h;
    depth<<<(n * m + 255) / 256, 256, 0, stream>>>(n, m, grid, pre, z);
    vote<<<dim3((m + 127) / 128, n), 128, 0, stream>>>(n, w, h, k, z, nn, back, forward, radius, tol,
                                                       threshold, output);
    return cudaGetLastError();
}
// Keep one strong anchor per spatial bin. Hash collisions only drop hypotheses.
// The grid is tied to the first registered camera, in units of camera-path radius.
using Key = unsigned long long;
__device__ inline float3 point(const Cam &cam, int j, float depth, int w, int h) {
    const auto &q = cam.p;
    float u = (j % w) + .5f, v = ((j / w) % h) + .5f;
    return make_float3((q[0] * u + q[1] * v + q[2]) * depth + q[3],
                       (q[4] * u + q[5] * v + q[6]) * depth + q[7],
                       (q[8] * u + q[9] * v + q[10]) * depth + q[11]);
}
__global__ void bin(int length, int w, int h, float scale, float thresh, float penalty, float angular,
                    const float4 *grid, const float4 *votes, const Cam *back, const Cam *guide,
                    Key *table, int mask) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= length)
        return;
    float4 s = votes[j];
    float merit = s.y - penalty * s.z;
    if (merit < thresh || s.w < angular)
        return;
    float3 p = point(back[j / (w * h)], j, s.x, w, h);
    const auto &q = guide->p;
    uint32_t key = 0;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        int i = j * 4;
        int v = __float2int_rd((q[i] * p.x + q[i + 1] * p.y + q[i + 2] * p.z + q[i + 3]) * scale);
        key ^= uint32_t(v) * (j == 0 ? 73856093U : j == 1 ? 19349663U : 83492791U);
    }
    key ^= key >> 16;
    const float rank = merit * (.5f + .5f * grid[j].w);
    Key pack = ((Key)__float_as_uint(rank) << 32) | unsigned(j);
    atomicMax(&table[key & mask], pack);
}
struct Sample {
    float x, y, z;
    int anchor;
    float support, free, angular, score;
};
__global__ void emit(const Key *table, int bins, int w, int h, const float4 *grid, const float4 *votes,
                     const Cam *back, Sample *output, int *count) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= bins || !table[id])
        return;
    int j = int(table[id] & 0xffffffffu);
    float4 s = votes[j];
    float3 p = point(back[j / (w * h)], j, s.x, w, h);
    output[atomicAdd(count, 1)] = Sample{p.x, p.y, p.z, j, s.y, s.z, s.w, grid[j].w};
}
extern "C" int choose(int length, int w, int h, float scale, float thresh, float penalty, float angular,
                      const float4 *grid, const float4 *votes, const Cam *back, const Cam *guide,
                      Key *table, int bins, Sample *samples, int *count, cudaStream_t stream) {
    bin<<<(length + 255) / 256, 256, 0, stream>>>(length, w, h, scale, thresh, penalty, angular, grid,
                                                  votes, back, guide, table, bins - 1);
    emit<<<(bins + 255) / 256, 256, 0, stream>>>(table, bins, w, h, grid, votes, back, samples, count);
    return cudaGetLastError();
}
