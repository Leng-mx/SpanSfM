#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>
#include <omp.h>
#include <Eigen/Core>
#include <Eigen/Geometry>

using namespace std;
// Each triangulation changes a single track's weight. Only cameras seeing
// that track need to change their PnP priority.
using V = Eigen::Vector3d;
using M = Eigen::Matrix3d;
struct Frontier {
    int n;
    vector<vector<int>> view, point;
    vector<V> d, anchor, r;
    vector<int> first;
    int *p;
    double *X, *quality, *votes, f2;
    Frontier(int n, int m, int l, int *c, int *p, double *unit, double *X, double *quality,
             double *votes, double focal, int *co)
        : n(n), view(n), point(m), d(m), anchor(m), r(l), first(m, -1), p(p), X(X), quality(quality),
          votes(votes), f2(focal * focal) {
        for (int i = 0; i < l; ++i) {
            r[i] = Eigen::Map<V>(unit + 3 * i);
            view[c[i]].push_back(i);
            for (int other : point[p[i]])
                co[other * n + c[i]]++;
            point[p[i]].push_back(c[i]);
        }
    }
    void add(int cam, double *A, double *b) {
        const M W = Eigen::Map<M>(A);
        V C = -W * Eigen::Map<V>(b);
        for (int i : view[cam]) {
            int k = p[i];
            V v = W * r[i];
            if (first[k] < 0) {
                first[k] = cam;
                d[k] = v;
                anchor[k] = C;
                continue;
            }
            V delta = C - anchor[k];
            double cos = d[k].dot(v), sin2 = 1 - cos * cos;
            if (sin2 < 1.6e-5 || sin2 <= quality[k])
                continue;
            double w = delta.dot(v), z = (delta.dot(d[k]) - cos * w) / sin2;
            double q = z * cos - w;
            if (z <= 0 || q <= 0)
                continue;
            V a = anchor[k] + z * d[k], b = C + q * v;
            double err = (a - b).squaredNorm() * f2;
            if (err > 25 * min(z * z, q * q))
                continue;
            double gain = sin2 / (1 + err / (4 * z * q));
            double old = quality[k];
            if (gain <= old)
                continue;
            Eigen::Map<V>(X + k * 3) = (a + b) * .5;
            quality[k] = gain;
            double inc = gain / (gain + .0008) - old / (old + .0008);
            for (int other : point[k])
                votes[other] += inc;
        }
    }
};
extern "C" Frontier *init(int n, int m, int l, int *c, int *p, double *unit, double *X, double *quality,
                          double *votes, double focal, int *co) {
    return new Frontier(n, m, l, c, p, unit, X, quality, votes, focal, co);
}
extern "C" void push(Frontier *f, int i, double *A, double *b) { f->add(i, A, b); }
extern "C" void release(Frontier *f) { delete f; }

#include <Eigen/Cholesky>
// Warm-start a resection with the pose of a covisible image. Reduce the
// Cauchy scale from a coarse field-of-view fraction to 2 px, then test the
// result against all the available correspondences before accepting it.
using V6 = Eigen::Matrix<double, 6, 1>;
extern "C" int resect(int n, const double *pts, const double *u, const double *K, double *A, double *b) {
    M R = Eigen::Map<M>(A).transpose();
    V t = Eigen::Map<V>(b);
    double fx = K[0], fy = K[4];
    for (double sigma : {80., 35., 14., 6., 3., 2., 2., 2.}) {
        Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
        V6 g = V6::Zero();
        int support = 0;
        for (int j = 0; j < n; j++) {
            V q = R * Eigen::Map<const V>(pts + 3 * j) + t;
            if (q.z() <= 0)
                continue;
            double iz = 1 / q.z(), x = q.x() * iz, y = q.y() * iz;
            double dx = u[2 * j] - (fx * x + K[2]), dy = u[2 * j + 1] - (fy * y + K[5]);
            double e = dx * dx + dy * dy;
            if (e > 100 * sigma * sigma)
                continue;
            support++;
            V6 a, h;
            a << iz, 0, -x * iz, -x * y, 1 + x * x, -y;
            h << 0, iz, -y * iz, -1 - y * y, x * y, x;
            double w = 1 / (1 + e / (sigma * sigma));
            H.noalias() += w * fx * fx * a * a.transpose() + w * fy * fy * h * h.transpose();
            g.noalias() += w * fx * dx * a + w * fy * dy * h;
        }
        if (support < 6)
            return 0;
        H.diagonal().array() *= 1.00001;
        V6 d = H.ldlt().solve(g);
        double angle = d.tail<3>().norm();
        if (angle > 1 || !d.allFinite())
            return 0;
        M D = angle < 1e-12 ? M::Identity().eval()
                            : Eigen::AngleAxisd(angle, d.tail<3>() / angle).toRotationMatrix();
        R = D * R;
        t = D * t + d.head<3>();
    }
    int inliers = 0;
    for (int j = 0; j < n; j++) {
        V q = R * Eigen::Map<const V>(pts + 3 * j) + t;
        if (q.z() <= 0)
            continue;
        double dx = u[2 * j] - (fx * q.x() / q.z() + K[2]),
               dy = u[2 * j + 1] - (fy * q.y() / q.z() + K[5]);
        if (dx * dx + dy * dy < 16)
            inliers++;
    }
    Eigen::Map<M> ar(A);
    ar = R.transpose();
    Eigen::Map<V> br(b);
    br = t;
    return inliers;
}

// Local motion support: two scene features seen from nearby cameras usually
// preserve their displacement vector more accurately than their absolute
// positions. Reject isolated correspondences before merging tracks.
extern "C" void support(float *edges, int *lengths, int cap, int count, const double *uv, int threads,
                        double ratio) {
#pragma omp parallel for schedule(dynamic, 8) num_threads(threads)
    for (int k = 0; k < count; k++) {
        struct Pair {
            float x, y, u, v, ratio;
        };
        int m = lengths[k];
        float *e = edges + k * cap * 3;
        vector<Pair> deltas;
        int strong = 0;
        for (int a = 0; a < m; a++) {
            int i = e[3 * a], j = e[3 * a + 1];
            float x = uv[i * 2], y = uv[i * 2 + 1];
            deltas.push_back({x, y, float(uv[j * 2]) - x, float(uv[j * 2 + 1]) - y, e[3 * a + 2]});
            strong += int(e[3 * a + 2] < .8f);
        }
        int out = 0;
        for (int a = 0; a < m; a++) {
            const auto &A = deltas[a];
            if (A.ratio > ratio)
                continue;
            int need = A.ratio < .68f ? 2 : (A.ratio < .84f ? 3 : 4);
            int votes = 0;
            for (int j = 0; j < m && votes < need; j++) {
                const auto &B = deltas[j];
                float x = A.x - B.x, y = A.y - B.y, u = A.u - B.u, v = A.v - B.v;
                float r = x * x + y * y;
                votes += int(r > 16.f && r < 57600.f && (u * u + v * v) < (64.f + .124f * r));
            }
            if (votes < need)
                continue;
            if (out != a)
                copy(e + 3 * a, e + 3 * a + 3, e + out * 3);
            out++;
        }
        lengths[k] = out < 8 || strong < 3 ? 0 : out;
    }
}
extern "C" void reset(Frontier *f) { fill(f->first.begin(), f->first.end(), -1); }
#include <Eigen/Eigenvalues>

// Triangulate independent landmark estimates on either side of a weak cut.
// All accumulators are private to a single invocation.
extern "C" void rayfit(int m, int l, const int *ci, const int *pi, const double *uv, const double *K,
                       const double *R, const double *t, double *X, double *w) {
    vector<M> H(m, M::Zero());
    vector<V> b(m, V::Zero());
    vector<int> n(m, 0), good(m, 0);
    for (int a = 0; a < l; a++) {
        int i = ci[a], j = pi[a];
        M W = Eigen::Map<const M>(R + 9 * i);
        V C = -W * Eigen::Map<const V>(t + 3 * i);
        V d = W * V((uv[2 * a] - K[2]) / K[0], (uv[2 * a + 1] - K[5]) / K[4], 1.);
        M P = M::Identity() - d * d.transpose() / d.squaredNorm();
        H[j] += P;
        b[j] += P * C;
        n[j]++;
    }
    for (int j = 0; j < m; j++)
        if (n[j] >= 2) {
            Eigen::Map<V>(X + 3 * j) = (H[j] + 1.e-10 * M::Identity()).ldlt().solve(b[j]);
            w[j] = Eigen::SelfAdjointEigenSolver<M>()
                       .computeDirect(H[j], Eigen::EigenvaluesOnly)
                       .eigenvalues()[0];
        }
    for (int a = 0; a < l; a++) {
        int i = ci[a], j = pi[a];
        V q = Eigen::Map<const M>(R + 9 * i).transpose() * Eigen::Map<V>(X + 3 * j) +
              Eigen::Map<const V>(t + 3 * i);
        if (q.z() <= 0)
            continue;
        double x = K[0] * q.x() / q.z() + K[2] - uv[2 * a],
               y = K[4] * q.y() / q.z() + K[5] - uv[2 * a + 1];
        good[j] += x * x + y * y < 9.;
    }
    for (int j = 0; j < m; j++)
        if (good[j] < 2 || good[j] < n[j] * .65)
            w[j] = 0.;
}
