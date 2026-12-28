#include <algorithm>
#include <unordered_set>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>
#include <omp.h>

namespace {
struct Vec {
    double x, y, z;
    Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
    Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec operator*(double a) const { return {x * a, y * a, z * a}; }
    double dot(Vec b) const { return x * b.x + y * b.y + z * b.z; }
    double sq() const { return dot(*this); }
};
struct PointHash {
    size_t operator()(const Vec &v) const noexcept {
        std::hash<double> h;
        return h(v.x) ^ (h(v.y) << 1) ^ (h(v.z) << 2);
    }
};
struct PointEq {
    bool operator()(const Vec &a, const Vec &b) const noexcept {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }
};
struct UV {
    double x, y;
};
struct Edge {
    float a, b, ratio;
};
struct Obs {
    Vec ray, C;
    int id;
};
struct Hit {
    Vec X;
    int a, b;
    double score;
};
struct Track {
    Vec X;
    int first, count;
};
struct Batch {
    std::vector<int> ids;
    std::vector<Track> tracks;
    std::vector<Hit> pairs;
};
struct Camera {
    Vec a, b, c;
};
// Least squares over lines with angular weights. For unit rays the projector
// is I - vv^T. Solve its weighted normal equations with a symmetric adjugate.
struct System {
    double xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
    Vec rhs{};
    void add(const Obs &o, double w) {
        Vec r = o.ray;
        xx += w * (1 - r.x * r.x);
        yy += w * (1 - r.y * r.y);
        zz += w * (1 - r.z * r.z);
        xy -= w * r.x * r.y;
        xz -= w * r.x * r.z;
        yz -= w * r.y * r.z;
        rhs = rhs + (o.C - r * r.dot(o.C)) * w;
    }
    Vec solve() const {
        double a = yy * zz - yz * yz, b = xz * yz - xy * zz, c = xy * yz - yy * xz,
               d = xx * zz - xz * xz, e = xy * xz - xx * yz, f = xx * yy - xy * xy;
        double det = xx * a + xy * b + xz * c;
        return Vec{a * rhs.x + b * rhs.y + c * rhs.z, b * rhs.x + d * rhs.y + e * rhs.z,
                   c * rhs.x + e * rhs.y + f * rhs.z} *
               (1. / det);
    }
};

struct Context {
    const Camera *R;
    const Vec *C;
    const double *K;
    const UV *xy;
    const int *sz;
    int cap;
    double sx, sy, range, min_sin2, max_err2, pair_err2;
    UV full(int id) const { return {(xy[id].x + .5) * sx - .5, (xy[id].y + .5) * sy - .5}; }
    Obs measure(int id) const {
        int c = id / cap;
        auto v = full(id);
        Vec d = R[c].a * ((v.x - K[2]) / K[0]) + R[c].b * ((v.y - K[5]) / K[4]) + R[c].c;
        return {d * (1. / sqrt(d.sq())), C[c], id};
    }
    bool seed(const Obs &u, const Obs &v, Vec &out, double &strength) const {
        double p = u.ray.dot(v.ray), det = 1 - p * p;
        if (!(det > min_sin2))
            return false;
        Vec diff = v.C - u.C;
        double a = diff.dot(u.ray), b = diff.dot(v.ray);
        double r = (a - b * p) / det, s = (a * p - b) / det;
        if (!(r > 0 && s > 0 && r + s < 2 * range))
            return false;
        Vec x = u.C + u.ray * r, y = v.C + v.ray * s;
        out = (x + y) * .5;
        strength = det / ((s + r) * (s + r));
        return (x - y).sq() < 4 * max_err2 * std::min(r * r, s * s);
    }
    double reproj(Vec X, const Obs &o) const {
        const auto &A = R[o.id / cap];
        Vec p = X - o.C;
        double z = p.dot(A.c);
        if (!(z > 0))
            return 1e30;
        auto v = full(o.id);
        double x = K[0] * (p.dot(A.a) / z) + K[2] - v.x, y = K[4] * (p.dot(A.b) / z) + K[5] - v.y;
        return x * x + y * y;
    }
    bool pair(const Obs &a, const Obs &b, Hit &res) const {
        Vec X;
        double strength;
        if (!seed(a, b, X, strength))
            return false;
        double e = std::max(reproj(X, a), reproj(X, b));
        if (!(e < pair_err2))
            return false;
        res = {X, a.id, b.id, strength / (1 + e)};
        return true;
    }
    void solve(std::vector<Obs> &obs, Batch &buf) const {
        const int n = obs.size();
        if (n < 2)
            return;
        if (n == 2) {
            Hit q{};
            if (pair(obs[0], obs[1], q)) {
                buf.tracks.push_back({q.X, (int)buf.ids.size(), 2});
                buf.ids.push_back(q.a);
                buf.ids.push_back(q.b);
            }
            return;
        }
        // Deterministic spread along the track. Limit hypotheses for long tracks.
        double best = 0;
        Vec X{};
        int k = std::min(6, n);
        for (int i = 0; i + 1 < k; i++)
            for (int j = i + 1; j < k; j++) {
                Vec x;
                double strength;
                if (seed(obs[(n - 1) * i / (k - 1)], obs[(n - 1) * j / (k - 1)], x, strength) &&
                    strength > best)
                    best = strength, X = x;
            }
        if (!best)
            return;
        for (int pass = 0; pass < 2; pass++) {
            System sys;
            int used = 0;
            for (auto &o : obs) {
                Vec d = X - o.C;
                double depth = o.ray.dot(d), d2 = depth * depth;
                double e = (d - o.ray * depth).sq();
                if (!(depth > 0 && e < max_err2 * d2 * (pass == 0 ? 4 : 1)))
                    continue;
                sys.add(o, 1. / (d2 + e / max_err2));
                used++;
            }
            if (used < 3 || 2 * used < n)
                return;
            X = sys.solve();
        }
        const int start = buf.ids.size();
        double mean = 0, maxsin2 = 0;
        Vec first{};
        for (auto &o : obs) {
            if (!(reproj(X, o) < pair_err2 * 4))
                continue;
            if ((int)buf.ids.size() == start)
                first = o.ray;
            double p = o.ray.dot(first);
            maxsin2 = std::max(maxsin2, 1 - p * p);
            mean += (X - o.C).dot(o.ray);
            buf.ids.push_back(o.id);
        }
        int count = (int)buf.ids.size() - start;
        if (count >= 3 && count * 2 >= n && mean < range * count && maxsin2 > min_sin2)
            buf.tracks.push_back({X, start, count});
        else
            buf.ids.resize(start);
    }
};
} // namespace

extern "C" int complete(int n, int cap, int nprev, int nobs, int nedges, int nlab, int nthreads, int w,
                        int h, int fw, int fh, int cell, double angle, double err, double maxrange,
                        double ratio, const Camera *R, const Vec *C, const double *K, const Vec *X,
                        const int *ci, const int *pi, const UV *uv, const Edge *edges, const int *labels,
                        const UV *xy, const int *sizes, Vec *newX, int *newci, int *newpi, UV *newuv,
                        int *info) try {
    int limit = n * cap;
    std::vector<double> lengths;
    // The median controls the far range, never the (arbitrary) scene scale.
    for (int i = 0; i < nobs; i += std::max(nobs / 8192, 1)) {
        if ((unsigned)ci[i] >= (unsigned)n || (unsigned)pi[i] >= (unsigned)nprev)
            return -1;
        lengths.push_back((C[ci[i]] - X[pi[i]]).sq());
    }
    if (lengths.empty())
        return -2;
    auto mid = lengths.begin() + lengths.size() / 2;
    std::nth_element(lengths.begin(), mid, lengths.end());
    double range = sqrt(*mid) * maxrange, amin = sin(angle * M_PI / 180.),
           e = err / std::min(K[0], K[4]);
    Context ctxt{R,     C,           K,         xy,       sizes, cap, double(w) / fw, double(h) / fh,
                 range, amin * amin, 4 * e * e, err * err};
    int stride = (fw + cell - 1) / cell, sz = (stride * ((fh + cell - 1) / cell) + 63) / 64;
    std::vector<uint64_t> occ(n * sz, 0);
    for (int i = 0; i < nobs; i++) {
        int c = ci[i];
        if ((unsigned)c >= (unsigned)n)
            return -1;
        double x = (uv[i].x + .5) / ctxt.sx, y = (uv[i].y + .5) / ctxt.sy;
        if (!(x >= 0 && x < fw && y >= 0 && y < fh))
            continue;
        int a = int(x) / cell + (int(y) / cell) * stride;
        occ[c * sz + (a >> 6)] |= 1ULL << (a & 63);
    }
    std::vector<int> head(nlab, -1), next(limit, -1);
    std::vector<unsigned char> valid(limit, 0);
    for (int c = 0; c < n; c++) {
        if ((unsigned)sizes[c] > (unsigned)cap)
            return -1;
        if (!std::isfinite(C[c].sq()))
            continue;
        for (int id = c * cap; id < c * cap + sizes[c]; id++) {
            double x = xy[id].x + .5, y = xy[id].y + .5;
            if (!(x >= 0 && x < fw && y >= 0 && y < fh))
                continue;
            int a = int(x) / cell + (int(y) / cell) * stride;
            if (occ[c * sz + (a >> 6)] >> (a & 63) & 1)
                continue;
            int l = labels[id];
            if (l >= nlab)
                return -1;
            if (l < 0)
                valid[id] = 1;
            else
                next[id] = head[l], head[l] = id;
        }
    }
    std::vector<Batch> batches(nthreads);
#pragma omp parallel num_threads(nthreads)
    {
        auto &out = batches[omp_get_thread_num()];
        std::vector<Obs> obs;
#pragma omp for schedule(static) nowait
        for (int l = 0; l < nlab; l++) {
            obs.clear();
            for (int i = head[l]; i >= 0; i = next[i])
                obs.push_back(ctxt.measure(i));
            ctxt.solve(obs, out);
        }
#pragma omp for schedule(static)
        for (int m = 0; m < nedges; m++) {
            Edge t = edges[m];
            if (!(t.a >= 0 && t.b >= 0 && t.a < limit && t.b < limit))
                continue;
            int a = (int)t.a, b = (int)t.b;
            if (!valid[a] || !valid[b] || t.ratio > ratio || a / cap == b / cap)
                continue;
            Hit q;
            if (ctxt.pair(ctxt.measure(a), ctxt.measure(b), q)) {
                q.score /= 1. + t.ratio * t.ratio;
                out.pairs.push_back(q);
            }
        }
    }
    int np = 0, no = 0;
    auto add = [&](int k) {
        newci[no] = k / cap;
        newpi[no] = nprev + np;
        newuv[no++] = ctxt.full(k);
    };
    // Multiple SIFT orientations can encode the same image correspondence.
    std::unordered_set<Vec, PointHash, PointEq> seen;
    seen.reserve(nlab + 1);
    std::vector<Hit> pairs;
    for (auto &b : batches) {
        for (auto &s : b.tracks) {
            if (!seen.insert(s.X).second)
                continue;
            for (int j = 0; j < s.count; j++)
                add(b.ids[s.first + j]);
            newX[np++] = s.X;
        }
        pairs.insert(pairs.end(), b.pairs.begin(), b.pairs.end());
    }
    info[2] = np;
    std::stable_sort(pairs.begin(), pairs.end(),
                     [](const Hit &a, const Hit &b) { return a.score > b.score; });
    for (const auto &p : pairs) {
        if (valid[p.a] && valid[p.b] && seen.insert(p.X).second) {
            add(p.a);
            add(p.b);
            valid[p.a] = valid[p.b] = 0;
            newX[np++] = p.X;
        }
    }
    info[0] = np;
    info[1] = no;
    return 0;
} catch (...) {
    return -3;
}
