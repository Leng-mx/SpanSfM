// Combine per-track support with angular leverage in camera space.
// Work directly on packed observations instead of expanding one pose per pixel.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
struct Summary {
    double rad = 0, sum[3] = {}, ss = 0;
    int n = 0;
};
struct Budget {
    double base = 0, support = 0, depth = 0;
};
extern "C" void confidence(int nc, int np, int no, int first, const int *c, const int *p,
                           const double *xy, const double *X, const double *R, const double *t,
                           const double *K, const double *C, double radius, double power, double trust,
                           double tail, float *w) {
    std::vector<Summary> tracks(np);
    std::vector<Budget> sums(nc);
    for (int i = 0; i < no; i++) {
        auto &a = tracks[p[i]];
        a.n++;
        if (i < first)
            continue;
        double u = (xy[i * 2] - K[2]) / (K[2] + .5), v = (xy[i * 2 + 1] - K[5]) / (K[5] + .5);
        a.rad += sqrt(u * u + v * v);
        for (int k = 0; k < 3; k++) {
            double d = C[3 * c[i] + k] / radius;
            a.sum[k] += d;
            a.ss += d * d;
        }
    }
    for (auto &a : tracks) {
        if (!a.n)
            continue;
        double var = a.ss / a.n;
        for (auto k : a.sum)
            var -= (k / a.n) * (k / a.n);
        a.rad = (a.rad / a.n * sqrt(std::max(0., var)) >= .1 ? 3. : 1.);
        a.ss = sqrt((double)std::clamp(a.n - 1, 1, 7));
        a.sum[0] = pow(std::clamp(a.n, 3, 24) / 6., tail);
    }
    for (int i = 0; i < no; i++) {
        const auto &a = tracks[p[i]];
        auto &b = sums[c[i]];
        b.base += a.rad;
        b.support += a.rad * a.ss;
    }
#pragma omp parallel for num_threads(6) schedule(static)
    for (int i = 0; i < no; i++) {
        const auto &a = tracks[p[i]];
        const auto &b = sums[c[i]];
        float value = a.rad * a.ss * b.base / b.support;
        if (power > 0) {
            auto r = R + 9 * c[i] + 6, x = X + 3 * p[i];
            double z = (r[0] * x[0] + r[1] * x[1] + r[2] * x[2] + t[3 * c[i] + 2]) / radius;
            double u = (xy[2 * i] - K[2]) / K[0], v = (xy[2 * i + 1] - K[5]) / K[4];
            double q = z * z / (1. + .5 * (u * u + v * v));
            value *= pow(std::max(.01, q / (1. + q)), power);
        }
        w[i] = value;
    }
    for (int i = 0; i < no; i++)
        sums[c[i]].depth += w[i];
    for (int i = 0; i < no; i++) {
        auto &b = sums[c[i]];
        w[i] *= b.base / b.depth;
        if (i < first)
            w[i] *= trust;
        w[i] *= tracks[p[i]].sum[0];
    }
}
extern "C" void cauchy(int n, const int *c, const int *p, const double *xy, const double *X,
                       const double *R, const double *t, const double *K, double scale, float *w) {
#pragma omp parallel for num_threads(6) schedule(static)
    for (int i = 0; i < n; i++) {
        auto r = R + 9 * c[i], x = X + 3 * p[i], b = t + 3 * c[i];
        double q[3];
        for (int k = 0; k < 3; k++)
            q[k] = r[3 * k] * x[0] + r[3 * k + 1] * x[1] + r[3 * k + 2] * x[2] + b[k];
        double u = K[0] * q[0] / q[2] + K[2] - xy[2 * i], v = K[4] * q[1] / q[2] + K[5] - xy[2 * i + 1];
        w[i] /= 1 + (u * u + v * v) / (scale * scale);
    }
}
