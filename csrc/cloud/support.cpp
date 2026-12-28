// Fuse the per-observation operations of cloud.support. Each track's
// reduction follows input order so summation is deterministic.
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
struct Track {
    int count = 0;
    double sum_range = 0., x = 0., y = 0., z = 0., sum_noise2 = 0.;
};
inline double dot(const double *r, double x, double y, double z) {
    return r[0] * x + r[1] * y + r[2] * z;
}
} // namespace

extern "C" int accumulate_support(int n, int m, int k, const double *X, const double *R, const double *C,
                                  const double *K, const int32_t *ci, const int32_t *pi,
                                  const double *uv, uint8_t *valid, uint8_t *keep, double *mean,
                                  double *spread, double *noise2) noexcept {
    if (n < 0 || m < 0 || k < 0)
        return 1;
    try {
        std::vector<Track> sums(m);
        for (int i = 0; i < k; ++i) {
            const int c = ci[i], p = pi[i];
            if (c < 0 || c >= n || p < 0 || p >= m)
                return 1;
            const auto *x = X + 3LL * p, *cam = C + 3LL * c, *r = R + 9LL * c, *v = uv + 2LL * i;
            double a = x[0] - cam[0], b = x[1] - cam[1], d = x[2] - cam[2];
            double dist = std::sqrt(a * a + b * b + d * d), z = dot(r + 6, a, b, d);
            valid[i] = (z > 0. && std::isfinite(dist) && std::isfinite(v[0]) && std::isfinite(v[1]));
            if (!valid[i])
                continue;
            double dx = dot(r, a, b, d) / z - (v[0] - K[2]) / K[0];
            double dy = dot(r + 3, a, b, d) / z - (v[1] - K[5]) / K[4];
            auto &s = sums[p];
            ++s.count;
            s.sum_range += dist;
            s.x += a / dist;
            s.y += b / dist;
            s.z += d / dist;
            s.sum_noise2 += dx * dx + dy * dy;
        }
        for (int i = 0; i < m; ++i) {
            const auto &s = sums[i];
            double den = s.count > 0 ? s.count : 1;
            mean[i] = s.sum_range / den;
            spread[i] = s.count - (s.x * s.x + s.y * s.y + s.z * s.z) / den;
            noise2[i] = s.sum_noise2 / den;
            keep[i] = (s.count >= 2 && spread[i] > s.count * 1.e-12);
        }
    } catch (...) {
        return 2;
    }
    return 0;
}
