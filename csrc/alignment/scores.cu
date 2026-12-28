#include <cuda_runtime.h>
#include <cmath>
// Torch CUDA on A100 uses one fused add for the first two products of
// this 3x3 by 3x1 batched projection. The last product rounds separately.
// Its three-element reduction tree uses (x + z) + y. Both affect ties.
__device__ inline float dot(const float *A, float a, float b, float c) {
    return __fmaf_rn(A[1], b, A[0] * a) + A[2] * c;
}
__device__ inline float reduce3(float x, float y, float z) { return (x + z) + y; }
__global__ void costKernel(const float *__restrict__ X, const float *__restrict__ C,
                           const float *__restrict__ P, const float *__restrict__ rays,
                           const float *__restrict__ uv, const bool *__restrict__ seen,
                           float *__restrict__ dst, int n, int m, int h, int w, int mode, float angle) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= m * n)
        return;
    int i = e / n, j = e - i * n;
    float score = 1.e3f;
    bool obs = seen[e];
    if (!((mode == 1 && obs) || (mode == 2 && !obs))) {
        const float *p = P + 9 * j;
        const float *r = rays + 3 * i;
        float a = X[3 * i] - C[3 * j], b = X[3 * i + 1] - C[3 * j + 1], c = X[3 * i + 2] - C[3 * j + 2];
        float z = dot(p + 6, a, b, c), x = dot(p, a, b, c), y = dot(p + 3, a, b, c);
        float mag = fabsf(z / uv[3 * i + 2] - 1.f);
        if (z > 0.f && x > 14.f * z && x < (w - 14) * z && y > 14.f * z && y < (h - 14) * z &&
            mag <= .7f) {
            float rr = reduce3(r[0] * r[0], r[1] * r[1], r[2] * r[2]);
            float bb = reduce3(a * a, b * b, c * c);
            float rb = reduce3(a * r[0], b * r[1], c * r[2]);
            float cs = rb * rsqrtf(rr * bb);
            float da = sqrtf(fmaxf(0.f, 2.f - 2.f * cs));
            if (da >= .001f && da <= .65f)
                score = fabsf(da - angle) + .2f * mag - (mode == 0 && obs ? 1.f : 0.f);
        }
    }
    dst[e] = score;
}
extern "C" int cost(const float *X, const float *C, const float *P, const float *rays, const float *uv,
                    const bool *seen, float *dst, int n, int m, int h, int w, int mode, float angle,
                    cudaStream_t s) {
    if (m)
        costKernel<<<(m * n + 255) / 256, 256, 0, s>>>(X, C, P, rays, uv, seen, dst, n, m, h, w, mode,
                                                       angle);
    return int(cudaGetLastError());
}
