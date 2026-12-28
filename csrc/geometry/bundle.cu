// Without WEIGHTED_BA, one warp processes each observation. WEIGHTED_BA
// assigns one warp per point and uses per-observation confidence weights.
// Fixed-intrinsics bundle adjustment. All optimization arrays remain on the
// device across LM steps. The CPU controls damping and fixes the final gauge.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using std::vector;
thread_local char message[512];

void check(cudaError_t x, int line) {
    if (x != cudaSuccess)
        throw std::runtime_error("CUDA line " + std::to_string(line) + " " + cudaGetErrorString(x));
}
void check(cusolverStatus_t x, int line) {
    if (x != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("cuSOLVER line " + std::to_string(line) + " status " +
                                 std::to_string(int(x)));
}
#define CHECK(x) check((x), __LINE__)

struct K {
    double fx, fy, cx, cy;
};
struct Pose {
    double r[9], t[3];
};
struct Obs {
#ifdef WEIGHTED_BA
    int c;
    float weight;
#else
    int c, point;
#endif
    double u, v;
};
struct Cross {
    double e[18];
}; // [camera tangent][point tangent]
struct Normal {
    double a, b, c, d, e, f;
    double3 bias;
};
struct Result {
    double cost, trial;
    int factor, solve;
};

__host__ __device__ inline double dot3(const double *a, const double3 &x) {
    return a[0] * x.x + a[1] * x.y + a[2] * x.z;
}
__host__ __device__ inline double3 project(const Pose &a, double3 x) {
    return make_double3(dot3(a.r, x) + a.t[0], dot3(a.r + 3, x) + a.t[1], dot3(a.r + 6, x) + a.t[2]);
}
__device__ inline double robust(double sq, double delta) {
    return sq <= delta * delta ? sq : delta * (2. * sqrt(sq) - delta);
}
__device__ inline void accumulate(double *target, double value) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        value += __shfl_down_sync(0xffffffff, value, i);
    if ((threadIdx.x & 31) == 0)
        atomicAdd(target, value);
}

// A thread owns a complete track. Compute its normal block, inverse and
// right-hand side while recording the cross terms in track order.
__global__ void linear(int m, int d, const int *__restrict__ off, const Obs *__restrict__ obs,
                       const Pose *__restrict__ poses, const double3 *__restrict__ xyz, K k,
                       double delta, double lambda, double *__restrict__ S, double *__restrict__ rhs,
                       Normal *__restrict__ P, Cross *__restrict__ E, Result *result) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double cost = 0;
    if (j < m) {
        double h[6] = {}, b[3] = {};
        const double3 X = xyz[j];
        for (int l = off[j]; l < off[j + 1]; ++l) {
            Obs o = obs[l];
            const Pose &p = poses[o.c];
            double3 y = project(p, X);
            double iz = 1. / y.z, u = y.x * iz, v = y.y * iz;
            double du = o.u - k.cx - k.fx * u, dv = o.v - k.cy - k.fy * v;
            double sq = du * du + dv * dv;
            double w = sq > delta * delta ? delta / sqrt(sq) : 1.;
#ifdef WEIGHTED_BA
            w *= o.weight;
            cost += o.weight * robust(sq, delta);
#else
            cost += robust(sq, delta);
#endif
            double fx = k.fx * iz, fy = k.fy * iz, g[3], q[3];
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                g[a] = fx * (p.r[a] - u * p.r[6 + a]);
                q[a] = fy * (p.r[3 + a] - v * p.r[6 + a]);
                b[a] += w * (du * g[a] + dv * q[a]);
#pragma unroll
                for (int c = 0; c <= a; ++c)
                    h[a * (a + 1) / 2 + c] += w * (g[a] * g[c] + q[a] * q[c]);
            }
            if (!o.c)
                continue;
            double ju[6] = {-k.fx * u * v, k.fx * (1 + u * u), -k.fx * v, fx, 0, -fx * u};
            double jv[6] = {-k.fy * (1 + v * v), k.fy * u * v, k.fy * u, 0, fy, -fy * v};
            int base = 6 * (o.c - 1);
#pragma unroll
            for (int a = 0; a < 6; ++a) {
                double wx = w * ju[a], wy = w * jv[a];
                atomicAdd(rhs + base + a, wx * du + wy * dv);
#pragma unroll
                for (int c = 0; c <= a; ++c) {
                    double val = wx * ju[c] + wy * jv[c];
                    atomicAdd(S + (base + c) * d + base + a, a == c ? val * (1. + lambda) : val);
                }
#pragma unroll
                for (int c = 0; c < 3; ++c)
                    E[l].e[3 * a + c] = wx * g[c] + wy * q[c];
            }
        }
        // Symmetric 3x3 inverse, lower-triangular packed order.
        double a = h[0] * (1. + lambda) + 1e-10, c = h[2] * (1. + lambda) + 1e-10,
               f = h[5] * (1. + lambda) + 1e-10;
        double u = h[1], v = h[3], z = h[4];
        double aa = c * f - z * z, bb = v * z - u * f, dd = u * z - v * c;
        double s = 1. / (a * aa + u * bb + v * dd);
        Normal H = {
            aa * s, bb * s, (a * f - v * v) * s, dd * s, (u * v - a * z) * s, (a * c - u * u) * s, {}};
        H.bias = make_double3(H.a * b[0] + H.b * b[1] + H.d * b[2], H.b * b[0] + H.c * b[1] + H.e * b[2],
                              H.d * b[0] + H.e * b[1] + H.f * b[2]);
        P[j] = H;
    }
    accumulate(&result->cost, cost);
}

__global__ void diagonal(int d, double *S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d)
        S[i * (d + 1)] += 1e-10;
}

__device__ inline double3 mult(const Normal &h, const double *p) {
    double a = p[0], b = p[1], c = p[2];
    return make_double3(a * h.a + b * h.b + c * h.d, a * h.b + b * h.c + c * h.e,
                        a * h.d + b * h.e + c * h.f);
}
#ifdef WEIGHTED_BA
// One warp per point. Each lane updates one Schur entry for each pair of
// views. Lanes 0..5 also handle the sixth column. Pose 0 stays fixed.
__global__ void eliminate(int m, int d, const int *__restrict__ off, const Obs *__restrict__ obs,
                          const Normal *__restrict__ P, Cross *__restrict__ E, double *__restrict__ S,
#else
// One warp per observation. Threads read E without overwriting it.
// For observation e on track j, emit the lower block row W_e V_j^-1 W_f^T.
// Back substitution uses V_j^-1 times a single sum, avoiding a second copy of E.
__global__ void eliminate(int ne, int d, const int *__restrict__ off, const Obs *__restrict__ obs,
                          const Normal *__restrict__ P, const Cross *__restrict__ E,
                          double *__restrict__ S,
#endif
                          double *__restrict__ rhs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
#ifdef WEIGHTED_BA
    int j = idx >> 5, lane = idx & 31;
    if (j >= m || lane >= 30)
        return;
#else
    int e = idx >> 5, lane = idx & 31;
    if (e >= ne || lane >= 30)
        return;
    int i = obs[e].c, j = obs[e].point;
    if (!i)
        return;
#endif
    int row = lane % 6, col = lane / 6;
    Normal H = P[j];
    int lo = off[j];
#ifdef WEIGHTED_BA
    for (int e = off[j + 1] - 1; e >= lo; --e) {
        int i = obs[e].c;
        if (!i)
            break;
        int r = (i - 1) * 6 + row;
        const double *x = E[e].e + 3 * row;
        double3 g = mult(H, x);
        if (col == 0)
            atomicAdd(rhs + r, -dot3(x, H.bias));
        for (int f = lo; f <= e; ++f) {
            int a = obs[f].c;
            if (!a)
                continue;
            int c = (a - 1) * 6;
            if (f != e || row >= col)
                atomicAdd(S + (c + col) * d + r, -dot3(E[f].e + 3 * col, g));
            if (col == 0 && (f != e || row == 5))
                atomicAdd(S + (c + 5) * d + r, -dot3(E[f].e + 15, g));
        }
        __syncwarp(0x3fffffff);
        if (col == 0) {
            double *q = E[e].e + 3 * row;
            q[0] = g.x;
            q[1] = g.y;
            q[2] = g.z;
        }
#else
    int r = (i - 1) * 6 + row;
    const double *x = E[e].e + 3 * row;
    double3 g = mult(H, x);
    if (col == 0) {
        atomicAdd(rhs + r, -dot3(x, H.bias));
    }
    for (int f = lo; f <= e; ++f) {
        int a = obs[f].c;
        if (!a)
            continue;
        int c = (a - 1) * 6;
        if (f != e || row >= col)
            atomicAdd(S + (c + col) * d + r, -dot3(E[f].e + 3 * col, g));
        if (col == 0 && (f != e || row == 5))
            atomicAdd(S + (c + 5) * d + r, -dot3(E[f].e + 15, g));
#endif
    }
}

__global__ void move_cameras(int n, const Pose *poses, const double *dx, Pose *next) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    Pose p = poses[i];
    if (!i) {
        next[i] = p;
        return;
    }
    const double *w = dx + 6 * (i - 1);
    double theta = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    double a = 0, b = 0;
    if (theta > 1e-14) {
        double s, c;
        sincos(theta, &s, &c);
        a = s / theta;
        b = (1. - c) / (theta * theta);
    }
    Pose q;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        double x = j == 3 ? p.t[0] : p.r[j], y = j == 3 ? p.t[1] : p.r[j + 3],
               z = j == 3 ? p.t[2] : p.r[j + 6];
        double u = w[1] * z - w[2] * y, v = w[2] * x - w[0] * z, h = w[0] * y - w[1] * x;
        x += a * u + b * (w[1] * h - w[2] * v);
        y += a * v + b * (w[2] * u - w[0] * h);
        z += a * h + b * (w[0] * v - w[1] * u);
        if (j == 3) {
            q.t[0] = x + w[3];
            q.t[1] = y + w[4];
            q.t[2] = z + w[5];
        } else {
            q.r[j] = x;
            q.r[j + 3] = y;
            q.r[j + 6] = z;
        }
    }
    next[i] = q;
}

__global__ void move_points(int m, const int *__restrict__ off, const Obs *__restrict__ obs,
                            const Pose *__restrict__ poses, const Pose *__restrict__ next,
                            const double3 *__restrict__ xyz, const Normal *__restrict__ P,
                            const Cross *__restrict__ E, const double *__restrict__ dx,
                            double3 *__restrict__ out, K k, double delta, Result *result) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double cost = 0;
    if (j < m) {
        int lo = off[j], hi = off[j + 1];
#ifdef WEIGHTED_BA
        double3 step = P[j].bias, X = xyz[j];
#else
        double temp[3] = {};
        double3 step = P[j].bias, X = xyz[j];
#endif
        for (int e = lo; e < hi; ++e) {
            int c = obs[e].c;
            if (!c)
                continue;
            const double *g = E[e].e;
            const double *v = dx + 6 * (c - 1);
#pragma unroll
            for (int r = 0; r < 6; ++r) {
#ifdef WEIGHTED_BA
                step.x -= g[3 * r] * v[r];
                step.y -= g[3 * r + 1] * v[r];
                step.z -= g[3 * r + 2] * v[r];
#else
                temp[0] += g[3 * r] * v[r];
                temp[1] += g[3 * r + 1] * v[r];
                temp[2] += g[3 * r + 2] * v[r];
#endif
            }
        }
#ifndef WEIGHTED_BA
        const double3 update = mult(P[j], temp);
        step.x -= update.x;
        step.y -= update.y;
        step.z -= update.z;
#endif
        if (lo < hi) {
            const auto &p = poses[obs[(lo + hi) / 2].c];
            double rel = dot3(p.r + 6, step) / (dot3(p.r + 6, X) + p.t[2]);
            double s = 1. / fmax(.5, 1. - rel);
            X.x += s * step.x;
            X.y += s * step.y;
            X.z += s * step.z;
        }
        out[j] = X;
        for (int e = lo; e < hi; ++e) {
            Obs o = obs[e];
            double3 y = project(next[o.c], X);
            if (y.z <= 1e-9) {
                cost = INFINITY;
                break;
            }
            double du = o.u - k.cx - k.fx * y.x / y.z, dv = o.v - k.cy - k.fy * y.y / y.z;
#ifdef WEIGHTED_BA
            cost += o.weight * robust(du * du + dv * dv, delta);
#else
            cost += robust(du * du + dv * dv, delta);
#endif
        }
    }
    accumulate(&result->trial, cost);
}

// A stream, solver handle and scratch allocations are exclusively leased
// by each concurrent solve. Returning a lease enables reuse across threads.
struct Buffer {
    void *ptr = nullptr;
    size_t cap = 0;
    void grow(size_t n) {
        if (n <= cap)
            return;
        if (ptr) {
            CHECK(cudaFree(ptr));
            ptr = nullptr;
            cap = 0;
        }
        const size_t bytes = ((n + (1 << 20) - 1) >> 20) << 20;
        CHECK(cudaMalloc(&ptr, bytes));
        cap = bytes;
    }
    ~Buffer() {
        if (ptr)
            cudaFree(ptr);
    }
};
struct Context {
    bool busy = false;
    cudaStream_t stream = nullptr;
    cusolverDnHandle_t solver = nullptr;
    Buffer buf, work;
    Context() {
        CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CHECK(cusolverDnCreate(&solver));
        CHECK(cusolverDnSetStream(solver, stream));
    }
    ~Context() {
        if (solver)
            cusolverDnDestroy(solver);
        if (stream)
            cudaStreamDestroy(stream);
    }
};
struct Pool {
    std::mutex mutex;
    vector<std::unique_ptr<Context>> storage;
};
Pool &pool() {
    static Pool p;
    return p;
}
struct Lease {
    Context *c = nullptr;
    Lease() {
        Pool &p = pool();
        std::lock_guard<std::mutex> lock(p.mutex);
        for (auto &item : p.storage)
            if (!item->busy) {
                c = item.get();
                break;
            }
        if (!c) {
            p.storage.emplace_back(new Context);
            c = p.storage.back().get();
        }
        c->busy = true;
    }
    ~Lease() {
        cudaStreamSynchronize(c->stream);
        std::lock_guard<std::mutex> lock(pool().mutex);
        c->busy = false;
    }
};
struct Layout {
    char *ptr;
    size_t offset = 0;
    template <class T> T *take(size_t n) {
        size_t a = offset;
        offset += (sizeof(T) * n + 255) & ~size_t(255);
        return ptr ? reinterpret_cast<T *>(ptr + a) : nullptr;
    }
};

int adjust(int n, int m, int ne, double *r, double *t, double *points, const int *ci, const int *pi,
#ifdef WEIGHTED_BA
           const double *uv, const K &k, int iterations, double delta, double lambda = 1e-3,
           const float *weights = nullptr) {
#else
           const double *uv, const K &k, int iterations, double delta, double lambda = 1e-3) {
#endif
    vector<Pose> cams(n);
    for (int i = 0; i < n; ++i) {
        std::memcpy(cams[i].r, r + 9 * i, 9 * sizeof(double));
        std::memcpy(cams[i].t, t + 3 * i, 3 * sizeof(double));
    }
    const Pose &p0 = cams[0];
    const double3 origin = make_double3(-p0.r[0] * p0.t[0] - p0.r[3] * p0.t[1] - p0.r[6] * p0.t[2],
                                        -p0.r[1] * p0.t[0] - p0.r[4] * p0.t[1] - p0.r[7] * p0.t[2],
                                        -p0.r[2] * p0.t[0] - p0.r[5] * p0.t[1] - p0.r[8] * p0.t[2]);
    auto extent = [&]() {
        double d = 0;
        for (int i = 1; i < n; ++i) {
            auto a = project(cams[i], origin);
            d += a.x * a.x + a.y * a.y + a.z * a.z;
        }
        return d;
    };
    double initial = extent();
    vector<int> offset(m + 1, 0), visible;
    visible.reserve(ne);
    bool ordered = true;
    for (int e = 0; e < ne; ++e) {
        int c = ci[e], j = pi[e];
        if (e && ci[e - 1] > c)
            ordered = false;
        if (c < 0 || c >= n || j < 0 || j >= m)
            return 1;
        const Pose &p = cams[c];
        const double *x = points + 3 * j;
        if (p.r[6] * x[0] + p.r[7] * x[1] + p.r[8] * x[2] + p.t[2] <= 1e-9)
            continue;
        ++offset[j + 1];
        visible.push_back(e);
    }
    if (visible.empty())
        return 0;
    for (int j = 0; j < m; ++j)
        offset[j + 1] += offset[j];
    vector<Obs> obs(visible.size());
    auto cursor = offset;
#ifdef WEIGHTED_BA
    for (int e : visible)
        obs[cursor[pi[e]]++] = {ci[e], weights ? weights[e] : 1.f, uv[2 * e], uv[2 * e + 1]};
#else
    for (int e : visible)
        obs[cursor[pi[e]]++] = {ci[e], pi[e], uv[2 * e], uv[2 * e + 1]};
#endif
    if (!ordered)
        for (int j = 0; j < m; ++j)
#ifdef WEIGHTED_BA
            std::sort(obs.begin() + offset[j], obs.begin() + offset[j + 1],
                      [](const Obs &a, const Obs &b) { return a.c < b.c; });
#else
        {
            auto first = obs.begin() + offset[j], last = obs.begin() + offset[j + 1];
            auto by_camera = [](const Obs &a, const Obs &b) { return a.c < b.c; };
            if (!std::is_sorted(first, last, by_camera))
                std::sort(first, last, by_camera);
        }
#endif

    CHECK(cudaSetDevice(0));
    Lease lease;
    Context &c = *lease.c;
    cudaStream_t stream = c.stream;
    int d = 6 * (n - 1);
    Pose *poses, *next;
    double3 *X, *Y;
    double *S, *dx;
    int *off;
    Obs *observations;
    Normal *P;
    Cross *E;
    Result *res;
    auto layout = [&](void *ptr) {
        Layout a{static_cast<char *>(ptr)};
        poses = a.take<Pose>(n);
        next = a.take<Pose>(n);
        X = a.take<double3>(m);
        Y = a.take<double3>(m);
        S = a.take<double>(size_t(d) * d);
        dx = a.take<double>(d);
        off = a.take<int>(m + 1);
        observations = a.take<Obs>(obs.size());
        P = a.take<Normal>(m);
        E = a.take<Cross>(obs.size());
        res = a.take<Result>(1);
        return a.offset;
    };
    c.buf.grow(layout(nullptr));
    layout(c.buf.ptr);
    int lwork = 0;
    CHECK(cusolverDnDpotrf_bufferSize(c.solver, CUBLAS_FILL_MODE_LOWER, d, S, d, &lwork));
    c.work.grow(sizeof(double) * lwork);
    CHECK(cudaMemcpyAsync(poses, cams.data(), sizeof(Pose) * n, cudaMemcpyHostToDevice, stream));
    CHECK(cudaMemcpyAsync(X, points, sizeof(double3) * m, cudaMemcpyHostToDevice, stream));
    CHECK(cudaMemcpyAsync(off, offset.data(), sizeof(int) * (m + 1), cudaMemcpyHostToDevice, stream));
    CHECK(cudaMemcpyAsync(observations, obs.data(), sizeof(Obs) * obs.size(), cudaMemcpyHostToDevice,
                          stream));
    for (int iter = 0; iter < iterations; ++iter) {
        bool accepted = false;
        double improvement = 0, cost = 0;
        for (int retry = 0; retry < 5; ++retry, lambda *= 10) {
            CHECK(cudaMemsetAsync(S, 0, sizeof(double) * size_t(d) * d, stream));
            CHECK(cudaMemsetAsync(dx, 0, sizeof(double) * d, stream));
            CHECK(cudaMemsetAsync(res, 0, sizeof(Result), stream));
            linear<<<(m + 127) / 128, 128, 0, stream>>>(m, d, off, observations, poses, X, k, delta,
                                                        lambda, S, dx, P, E, res);
            diagonal<<<(d + 255) / 256, 256, 0, stream>>>(d, S);
#ifdef WEIGHTED_BA
            eliminate<<<(m + 3) / 4, 128, 0, stream>>>(m, d, off, observations, P, E, S, dx);
#else
            eliminate<<<(obs.size() + 3) / 4, 128, 0, stream>>>(obs.size(), d, off, observations, P, E,
                                                                S, dx);
#endif
            CHECK(cudaGetLastError());
            CHECK(cusolverDnDpotrf(c.solver, CUBLAS_FILL_MODE_LOWER, d, S, d,
                                   static_cast<double *>(c.work.ptr), lwork, &res->factor));
            CHECK(cusolverDnDpotrs(c.solver, CUBLAS_FILL_MODE_LOWER, d, 1, S, d, dx, d, &res->solve));
            move_cameras<<<(n + 127) / 128, 128, 0, stream>>>(n, poses, dx, next);
            move_points<<<(m + 127) / 128, 128, 0, stream>>>(m, off, observations, poses, next, X, P, E,
                                                             dx, Y, k, delta, res);
            CHECK(cudaGetLastError());
            Result result;
            CHECK(cudaMemcpyAsync(&result, res, sizeof(result), cudaMemcpyDeviceToHost, stream));
            CHECK(cudaStreamSynchronize(stream));
            if (result.factor || result.solve)
                continue;
            cost = result.cost;
            if (result.trial < cost) {
                std::swap(poses, next);
                std::swap(X, Y);
                lambda = std::max(1e-9, lambda * .25);
                accepted = true;
                improvement = cost - result.trial;
                break;
            }
        }
        if (!accepted || improvement <= 1e-8 * cost)
            break;
    }
    CHECK(cudaMemcpyAsync(cams.data(), poses, sizeof(Pose) * n, cudaMemcpyDeviceToHost, stream));
    CHECK(cudaMemcpyAsync(points, X, sizeof(double3) * m, cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    double final = extent();
    double scale = initial > 1e-18 && final > 1e-18 ? std::sqrt(initial / final) : 1.;
    for (int i = 1; i < n; ++i) {
        std::memcpy(r + 9 * i, cams[i].r, sizeof(double) * 9);
        for (int j = 0; j < 3; ++j)
            t[3 * i + j] = scale * cams[i].t[j] + (scale - 1.) * dot3(cams[i].r + 3 * j, origin);
    }
    for (int j = 0; j < m; ++j) {
        points[3 * j] = origin.x + scale * (points[3 * j] - origin.x);
        points[3 * j + 1] = origin.y + scale * (points[3 * j + 1] - origin.y);
        points[3 * j + 2] = origin.z + scale * (points[3 * j + 2] - origin.z);
    }
    return 0;
}
} // namespace

extern "C" const char *ba_error() { return message; }
#ifndef WEIGHTED_BA
extern "C" int ba_refine(int n, int m, int ne, double *R, double *t, double *X, const int *ci,
                         const int *pi, const double *uv, const double *Kmat, int iterations,
                         double delta) {
    try {
        K k{Kmat[0], Kmat[4], Kmat[2], Kmat[5]};
        return adjust(n, m, ne, R, t, X, ci, pi, uv, k, iterations, delta);
    } catch (const std::exception &e) {
        std::snprintf(message, sizeof(message), "%s", e.what());
        return 2;
    }
}
#endif

// Re-measured tracks start from a previously converged map. The caller may
// reduce the initial damping without changing the cold-start interface.
#ifdef WEIGHTED_BA
extern "C" int ba_refine_weighted(int n, int m, int ne, double *R, double *t, double *X, const int *ci,
#else
extern "C" int ba_refine_warm(int n, int m, int ne, double *R, double *t, double *X, const int *ci,
#endif
                                  const int *pi, const double *uv, const double *Kmat, int iterations,
#ifdef WEIGHTED_BA
                                  double delta, double damping, const float *weights) {
#else
                              double delta, double damping) {
#endif
    try {
        if (!(damping > 0) || !std::isfinite(damping))
            throw std::invalid_argument("BA damping must be positive and finite");
        K k{Kmat[0], Kmat[4], Kmat[2], Kmat[5]};
#ifdef WEIGHTED_BA
        return adjust(n, m, ne, R, t, X, ci, pi, uv, k, iterations, delta, damping, weights);
#else
        return adjust(n, m, ne, R, t, X, ci, pi, uv, k, iterations, delta, damping);
#endif
    } catch (const std::exception &e) {
        std::snprintf(message, sizeof(message), "%s", e.what());
        return 2;
    }
}
