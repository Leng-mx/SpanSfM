// A calibrated three-point hypothesis generator and deterministic consensus.
// The native OpenCV pose refit remains in the Python caller.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <Eigen/Core>
#include <Eigen/Geometry>
using V = Eigen::Vector3d;
using M = Eigen::Matrix3d;
using std::sqrt;
namespace {
int cubic(double a, double b, double c, double d, double *roots) {
    double u = b / (3 * a), p = c / (3 * a) - u * u, q = d / (2 * a) - u * (1.5 * p + .5 * u * u);
    double disc = q * q + p * p * p;
    if (disc >= 0) {
        double t = sqrt(disc);
        roots[0] = std::cbrt(-q + t) + std::cbrt(-q - t) - u;
        return 1;
    }
    double t = sqrt(-p);
    double phi = std::acos(std::clamp(-q / (t * t * t), -1., 1.)) / 3;
    double m = t * std::cos(phi), s = t * std::sin(phi) * 1.7320508075688772;
    roots[0] = -m - s - u;
    roots[1] = -m + s - u;
    roots[2] = 2 * m - u;
    return 3;
}
int real_roots(const double *c, double *out) {
    if (!(std::abs(c[4]) > 1e-18))
        return 0;
    double stops[5] = {-1.};
    int n = cubic(4 * c[4], 3 * c[3], 2 * c[2], c[1], stops + 1) + 1;
    double bound = 1.;
    for (int i = 0; i < 4; i++)
        bound = std::max(bound, 1 + std::abs(c[i] / c[4]));
    stops[n++] = bound;
    auto value = [&](double x) { return (((c[4] * x + c[3]) * x + c[2]) * x + c[1]) * x + c[0]; };
    double a = -1., fa = value(a);
    int m = 0;
    for (int i = 1; i < n; i++) {
        double b = stops[i];
        if (!(b > a))
            continue;
        double fb = value(b);
        if ((fa < 0) != (fb < 0)) {
            double l = a, h = b;
            for (int k = 0; k < 45; k++) {
                double x = (l + h) * .5;
                if ((value(x) < 0) == (fa < 0))
                    l = x;
                else
                    h = x;
            }
            out[m++] = .5 * (l + h);
        }
        a = b;
        fa = fb;
    }
    return m;
}
inline M frame(const V &u, const V &v) {
    M x;
    x.col(0) = u.normalized();
    x.col(2) = u.cross(v).normalized();
    x.col(1) = x.col(2).cross(x.col(0));
    return x;
}
struct Data {
    V x, r;
    double u, v;
};
struct Model {
    M A;
    V t;
};
inline double error(const Model &model, const Data &d, const double *K) {
    V v = model.A * d.x + model.t;
    double a = v.x() / v.z() * K[0] + K[2] - d.u, b = v.y() / v.z() * K[4] + K[5] - d.v;
    return a * a + b * b;
}
// Depth ratios b=z2/z1 and c=z3/z1 satisfy two cosine laws.
// Eliminating c gives a quartic in b-1, a well-scaled variable on short baselines.
int candidate(const Data *x, const int *s, const double *K, Model &best) {
    const auto &a = x[s[0]];
    const auto &b = x[s[1]];
    const auto &c = x[s[2]];
    const auto &d = x[s[3]];
    V e = b.x - a.x, f = c.x - a.x;
    double ab = e.squaredNorm(), ac = f.squaredNorm(), bc = (e - f).squaredNorm();
    if (!(ab > 1e-15 && ac > 1e-15 && bc > 1e-15))
        return 0;
    double U = ac / ab, VV = bc / ab;
    double q = a.r.dot(c.r), r = b.r.dot(c.r), h = 2 * (1 - a.r.dot(b.r));
    double N[3] = {(U - VV) * h, 2 + (U - VV) * h, 1 + U - VV}, L[2] = {2 * (r - q), 2 * r},
           Z[3] = {1 - U * h, -U * h, -U};
    double coef[5] = {};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++)
            coef[i + j] += N[i] * N[j];
        for (int j = 0; j < 2; j++)
            coef[i + j] -= 2 * q * N[i] * L[j];
        for (int j = 0; j < 2; j++)
            for (int k = 0; k < 2; k++)
                coef[i + j + k] += Z[i] * L[j] * L[k];
    }
    double roots[4];
    int count = real_roots(coef, roots);
    double low = 1e100;
    M F = frame(e, f);
    for (int k = 0; k < count; k++) {
        double z = roots[k], B = 1 + z, C = ((N[2] * z + N[1]) * z + N[0]) / (L[0] + L[1] * z);
        if (!(B > 0 && C > 0))
            continue;
        double length = sqrt(ab / (z * z + h * B));
        V origin = length * a.r;
        M A = frame(B * b.r - a.r, C * c.r - a.r) * F.transpose();
        Model trial{A, origin - A * a.x};
        double cost = error(trial, d, K);
        if (cost < low) {
            low = cost;
            best = trial;
        }
    }
    return low < 1e100;
}
} // namespace
extern "C" int hypotheses(int n, const double *pts, const double *uv, const double *K, int *choices,
                          int *votes) {
    if (n < 5 || n > 100)
        return 0;
    Data data[100];
    for (int i = 0; i < n; i++) {
        auto &d = data[i];
        d.x = Eigen::Map<const V>(pts + 3 * i).cast<float>().cast<double>();
        d.u = float(uv[2 * i]);
        d.v = float(uv[2 * i + 1]);
        d.r = V((d.u - K[2]) / K[0], (d.v - K[5]) / K[4], 1.).normalized();
    }
    uint64_t state = ~uint64_t(0);
    std::fill_n(votes, 48, 0);
    int bound = 48, top = 4;
    for (int k = 0; k < bound; k++) {
        int *s = choices + 4 * k;
        for (int j = 0; j < 4;) {
            state = uint32_t(state) * uint64_t(4164903690u) + (state >> 32);
            int i = uint32_t(state) % n;
            if (std::find(s, s + j, i) == s + j)
                s[j++] = i;
        }
        Model model;
        int hits = 0;
        if (candidate(data, s, K, model)) {
            for (int i = 0; i < n; i++)
                hits += error(model, data[i], K) <= 16.;
        }
        votes[k] = hits;
        if (hits > top) {
            top = hits;
            double p = double(hits) / n;
            if (hits == n)
                break;
            bound = std::min(bound, int(std::nearbyint(std::log(.005) / std::log1p(-p * p * p * p))));
        }
    }
    return 48;
}

// Gather selected 3D/2D rows and test the two already-registered, overlapping
// cameras in rank order without allocating per-camera temporary NumPy arrays.
using Fit = int (*)(int, const double *, const double *, const double *, double *, double *);
extern "C" int warm(Fit fit, int n, const int64_t *ids, const int *index, const double *X,
                    const double *uv, const double *K, const double *R, const double *t, int j, int k,
                    double *A, double *b, double *pts, double *pixels) {
    for (int i = 0; i < n; i++) {
        int row = ids[i], l = index[row];
        for (int a = 0; a < 3; a++)
            pts[3 * i + a] = X[row * 3 + a];
        pixels[2 * i] = uv[2 * l];
        pixels[2 * i + 1] = uv[2 * l + 1];
    }
    for (int ref : {j, k}) {
        if (ref < 0)
            break;
        std::copy_n(R + 9 * ref, 9, A);
        std::copy_n(t + 3 * ref, 3, b);
        if (fit(n, pts, pixels, K, A, b) >= std::max(8., .43 * n))
            return 1;
    }
    return 0;
}
