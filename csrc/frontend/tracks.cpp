// Join the best descriptor matches first, allowing at most one observation per view.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>
using namespace std;
struct Dsu {
    vector<int> p, sz;
    int words;
    vector<uint64_t> used;
    Dsu(int n, int cams, int stride) : p(n), sz(n, 1), words((cams + 63) / 64), used(n * words) {
        iota(p.begin(), p.end(), 0);
        for (int i = 0; i < n; i++)
            used[i * words + i / stride / 64] = 1ULL << (i / stride % 64);
    }
    int get(int i) { return p[i] == i ? i : p[i] = get(p[i]); }
    void join(int a, int b) {
        a = get(a);
        b = get(b);
        if (a == b)
            return;
        if (sz[a] < sz[b])
            swap(a, b);
        for (int k = 0; k < words; k++)
            if (used[a * words + k] & used[b * words + k])
                return;
        for (int k = 0; k < words; k++)
            used[a * words + k] |= used[b * words + k];
        sz[a] += sz[b];
        p[b] = a;
    }
};

// Preserve the tie order of a single serial libstdc++ sort.
// Only execute disjoint segments of partitioned ranges in parallel. The final
// insertion pass is stable. Equal keys in different segments remain in order.
struct Edge {
    int a, b;
    float w;
};
static void divide_sort(Edge *p, Edge *q, int depth) {
    auto lt = __gnu_cxx::__ops::__iter_comp_iter([](Edge a, Edge b) { return a.w < b.w; });
    while (q - p > 24000 && depth > 0) {
        Edge *cut = std::__unguarded_partition_pivot(p, q, lt);
        depth--;
#pragma omp task firstprivate(cut, q, depth)
        divide_sort(cut, q, depth);
        q = cut;
    }
    std::__introsort_loop(p, q, depth, lt);
    std::__final_insertion_sort(p, q, lt);
}
extern "C" int burst_tracks(float *edges, const int *lengths, int batch, int cams, int stride,
                            int minobs, int *out, int *total) {
    int count = 0;
    for (int i = 0; i < batch; ++i) {
        if (lengths[i]) {
            std::memmove(edges + 3 * count, edges + 3 * i * stride, 12 * lengths[i]);
            count += lengths[i];
        }
    }
    *total = count;
    if (!count)
        return 0;
    int n = cams * stride;
    vector<Edge> a(count);
    Edge *ptr = a.data();
#pragma omp parallel num_threads(12)
    {
#pragma omp for
        for (int i = 0; i < count; i++)
            ptr[i] = {int(edges[3 * i]), int(edges[3 * i + 1]), edges[3 * i + 2]};
#pragma omp single
        divide_sort(ptr, ptr + count, 2 * std::__lg(count));
    }
    Dsu d(n, cams, stride);
    for (const auto &e : a)
        d.join(e.a, e.b);
    std::fill_n(out, n, -1);
    int m = 0;
    for (int i = 0; i < n; i++) {
        int r = d.get(i);
        if (d.sz[r] < minobs)
            continue;
        if (out[r] < 0)
            out[r] = m++;
        out[i] = out[r];
    }
    return m;
}

extern "C" void build_rows(int n, int len, const int *c, const int *p, int *head, int64_t *ids) {
    std::fill_n(head, n + 1, 0);
    for (int i = 0; i < len; i++)
        head[c[i] + 1]++;
    std::partial_sum(head, head + n + 1, head);
    std::vector<int> slots(head, head + n);
    for (int i = 0; i < len; i++)
        ids[slots[c[i]]++] = p[i];
    for (int i = 0; i < n; i++)
        std::sort(ids + head[i], ids + head[i + 1]);
}
using Push = void (*)(void *, int, double *, double *);
extern "C" void replay(Push add, void *f, int n, const int *order, double *R, double *t) {
    for (int i = 0; i < n; i++)
        add(f, order[i], R + 9 * order[i], t + 3 * order[i]);
}
