// CPU kernels for in-memory calibrated tracks. No data survives a call.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace {
using Point = std::array<double, 3>;
inline Point center(const double *R, const double *t, int i) {
    const double *r = R + 9 * i, *q = t + 3 * i;
    Point a;
    for (int k = 0; k < 3; k++)
        a[k] = -(r[k] * q[0] + r[k + 3] * q[1] + r[k + 6] * q[2]);
    return a;
}
inline double dot(const Point &x, const Point &y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; }
inline Point ray(Point a, const double *x) {
    for (int k = 0; k < 3; k++)
        a[k] = x[k] - a[k];
    double length = std::max(1e-12, std::sqrt(dot(a, a)));
    for (double &z : a)
        z /= length;
    return a;
}
inline double project(const double *R, const double *t, const double *K, const double *X, int i, int j,
                      const double *v, double &u, double &w) {
    const double *r = R + 9 * i, *q = t + 3 * i, *x = X + 3 * j;
    double z = r[6] * x[0] + r[7] * x[1] + r[8] * x[2] + q[2];
    if (!(z > 0))
        return std::numeric_limits<double>::infinity();
    u = (r[0] * x[0] + r[1] * x[1] + r[2] * x[2] + q[0]) / z * K[0] + K[2];
    w = (r[3] * x[0] + r[4] * x[1] + r[5] * x[2] + q[1]) / z * K[4] + K[5];
    double dx = u - v[0], dy = w - v[1];
    return dx * dx + dy * dy;
}
} // namespace
// Gate observations, count support and compact the surviving map in observation
// order. Unregistered cameras and unsupported landmarks are ignored before projection.
extern "C" void pack(int n, int m, int l, const double *R, const double *t, const double *K,
                     const double *X, const int *c, const int *p, const double *uv, const int *remap,
                     const double *quality, double threshold, int *points, int *ci, int *pi, double *v,
                     int *counts) {
    std::vector<int> count(m);
    std::vector<unsigned char> mask(l);
    for (int k = 0; k < l; k++) {
        int i = c[k], j = p[k];
        if ((remap && remap[i] < 0) || (quality && !(quality[j] > 0)))
            continue;
        double x, y;
        if (project(R, t, K, X, i, j, uv + 2 * k, x, y) < threshold) {
            count[j]++;
            mask[k] = 1;
        }
    }
    int kept = 0;
    for (int j = 0; j < m; j++) {
        if (count[j] >= 3) {
            points[kept] = j;
            count[j] = kept++;
        } else
            count[j] = -1;
    }
    int rows = 0;
    for (int k = 0; k < l; k++)
        if (mask[k] && count[p[k]] >= 0) {
            ci[rows] = remap ? remap[c[k]] : c[k];
            pi[rows] = count[p[k]];
            v[2 * rows] = uv[2 * k];
            v[2 * rows + 1] = uv[2 * k + 1];
            rows++;
        }
    counts[0] = kept;
    counts[1] = rows;
}

// Preserve the original warp tracker job format. Compute one observing anchor
// per point from ray spread and reprojection quality.
struct Job {
    int a, b;
    float x, y, u, v;
};
extern "C" void anchor_jobs(int n, int m, int l, const double *R, const double *t, const double *K,
                            const double *X, const int *c, const int *p, const double *uv, Job *jobs) {
    std::vector<Point> centers(n), rays(l), mean(m);
    std::vector<double> err(l), best(m, std::numeric_limits<double>::infinity());
    std::vector<int> counts(m), anchor(m, -1);
    for (int i = 0; i < n; i++)
        centers[i] = center(R, t, i);
    for (int k = 0; k < l; k++) {
        int i = c[k], j = p[k];
        auto v = uv + 2 * k;
        double u = v[0], w = v[1];
        err[k] = std::sqrt(project(R, t, K, X, i, j, v, u, w));
        rays[k] = ray(centers[i], X + 3 * j);
        for (int a = 0; a < 3; a++)
            mean[j][a] += rays[k][a];
        counts[j]++;
        jobs[k] = {i,
                   i,
                   float(v[0]),
                   float(v[1]),
                   float(v[0] + .75 * (u - v[0])),
                   float(v[1] + .75 * (w - v[1]))};
    }
    for (int k = 0; k < l; k++) {
        int j = p[k];
        Point d;
        for (int a = 0; a < 3; a++)
            d[a] = rays[k][a] - mean[j][a] / counts[j];
        double cost = std::sqrt(dot(d, d)) + .1 * std::min(err[k], 5.);
        if (cost <= best[j]) {
            best[j] = cost;
            anchor[j] = k;
        }
    }
    for (int k = 0; k < l; k++) {
        int a = anchor[p[k]];
        if (a < 0)
            continue;
        jobs[k].a = c[a];
        jobs[k].x = uv[2 * a];
        jobs[k].y = uv[2 * a + 1];
    }
}
