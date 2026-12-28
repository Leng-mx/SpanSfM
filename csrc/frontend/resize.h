#pragma once
// Stream scanlines through BGR2GRAY and area downsampling without an intermediate image.
// Keep the horizontal and vertical sums in float and round after each multiply and add.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using Byte = unsigned char;
#if defined(__AVX512VNNI__) && defined(__AVX512VBMI__)
#include <immintrin.h>
constexpr int maxTaps = 6;
struct Weights {
    int start = 0, n = 0;
    float a[maxTaps]{};
};

static std::vector<Weights> area(int src, int dst) {
    std::vector<Weights> out(dst);
    double scale = 1. / (static_cast<double>(dst) / src);
    for (int i = 0; i < dst; i++) {
        double lo = i * scale, hi = lo + scale;
        double cell = std::min(scale, src - lo);
        int end = std::min(int(floor(hi)), src - 1);
        int begin = std::min(int(ceil(lo)), end);
        Weights &w = out[i];
        w.start = begin;
        if (begin - lo > 1e-3) {
            --w.start;
            w.a[w.n++] = (begin - lo) / cell;
        }
        for (int j = begin; j < end; j++)
            w.a[w.n++] = 1. / cell;
        if (hi - end > 1e-3)
            w.a[w.n++] = std::min({hi - end, 1., cell}) / cell;
    }
    return out;
}

struct alignas(64) Group {
    float weight[maxTaps][16]{};
    Byte gather[maxTaps][16]{};
    int start = 0, n = 0;
};

// cv::COLOR_BGR2GRAY uses B/G/R = 3735/19235/9798 in Q15.
// Two dot products encode each coefficient as high*256 + signed low.
static inline void gray(const Byte *src, Byte *dst, int w) {
    auto map = _mm512_setr_epi32(0x020100, 0x050403, 0x080706, 0x0b0a09, 0x0e0d0c, 0x11100f, 0x141312,
                                 0x171615, 0x1a1918, 0x1d1c1b, 0x201f1e, 0x232221, 0x262524, 0x292827,
                                 0x2c2b2a, 0x2f2e2d);
    auto high = _mm512_set1_epi32(0x264b0f);
    auto low = _mm512_set1_epi32(0x462397);
    for (int i = 0; i < w; i += 16) {
        auto mask = (uint64_t(1) << (3 * std::min(16, w - i))) - 1;
        auto bytes = _mm512_maskz_loadu_epi8(mask, src + 3 * i);
        auto vec = _mm512_permutexvar_epi8(map, bytes);
        auto y = _mm512_dpbusd_epi32(_mm512_set1_epi32(64), vec, high);
        y = _mm512_dpbusd_epi32(_mm512_slli_epi32(y, 8), vec, low);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i),
                         _mm512_cvtepi32_epi8(_mm512_srli_epi32(y, 15)));
    }
}

static inline void resample(const Byte *row, const Group &g, float *out) {
    auto bytes = _mm512_loadu_si512(row + g.start);
    auto bytes_hi = _mm512_loadu_si512(row + g.start + 64);
    auto sum = _mm512_setzero_ps();
    for (int j = 0; j < g.n; j++) {
        auto idx = _mm_loadu_si128(reinterpret_cast<const __m128i *>(g.gather[j]));
        auto p = _mm512_permutex2var_epi8(bytes, _mm512_castsi128_si512(idx), bytes_hi);
        auto value = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(p)));
        sum = _mm512_add_ps(sum, _mm512_mul_ps(value, _mm512_load_ps(g.weight[j])));
    }
    _mm512_storeu_ps(out, sum);
}

static int gray_simd(const Byte *src, int n, int w, int h, int ow, int oh, int workers, Byte *dst) {
    if (ow < 16 || ow % 16 || oh < 1 || w < ow || h < oh || w > ow * 5 || h > oh * 5 ||
        (w % ow == 0 && h % oh == 0))
        return 1;
    auto wx = area(w, ow), wy = area(h, oh);
    std::vector<Group> groups(ow / 16);
    for (int i = 0; i < ow; i++) {
        auto &g = groups[i / 16];
        if (i % 16 == 0)
            g.start = wx[i].start;
        g.n = std::max(g.n, wx[i].n);
        for (int j = 0; j < wx[i].n; j++) {
            int off = wx[i].start + j - g.start;
            if (off >= 128)
                return 1;
            g.gather[j][i % 16] = off;
            g.weight[j][i % 16] = wx[i].a[j];
        }
    }
#pragma omp parallel num_threads(workers)
    {
        std::vector<Byte> line(w + 128);
        std::vector<float> temp(ow), sum(ow);
#pragma omp for schedule(dynamic, 1)
        for (int image = 0; image < n; image++) {
            auto *input = src + (size_t)image * w * h * 3;
            auto *output = dst + (size_t)image * ow * oh;
            int prev = -1;
            for (int y = 0; y < oh; y++) {
                auto &v = wy[y];
                std::fill(sum.begin(), sum.end(), 0.f);
                for (int j = 0; j < v.n; j++) {
                    int sy = v.start + j;
                    if (prev != sy) {
                        gray(input + sy * w * 3, line.data(), w);
                        for (int x = 0; x < ow; x += 16)
                            resample(line.data(), groups[x / 16], temp.data() + x);
                        prev = sy;
                    }
                    auto coeff = _mm512_set1_ps(v.a[j]);
                    for (int x = 0; x < ow; x += 16) {
                        auto s = _mm512_loadu_ps(sum.data() + x);
                        auto val = _mm512_mul_ps(_mm512_loadu_ps(temp.data() + x), coeff);
                        _mm512_storeu_ps(sum.data() + x, _mm512_add_ps(s, val));
                    }
                }
                for (int x = 0; x < ow; x += 16) {
                    auto rounded = _mm512_cvtps_epi32(_mm512_loadu_ps(sum.data() + x));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(output + y * ow + x),
                                     _mm512_cvtusepi32_epi8(rounded));
                }
            }
        }
    }
    return 0;
}
#endif

// Portable area resampler for machines without AVX-512 and images outside
// the vector kernel's width, scale and alignment constraints.
struct Tap {
    int index;
    float weight;
};
static std::vector<std::vector<Tap>> intervals(int src, int dst) {
    std::vector<std::vector<Tap>> taps(dst);
    double scale = 1. / (double(dst) / src);
    for (int i = 0; i < dst; ++i) {
        double lo = i * scale, hi = std::min(double(src), lo + scale);
        for (int j = int(lo); j < hi; ++j) {
            double width = std::min(double(j + 1), hi) - std::max(double(j), lo);
            if (width > std::min(1e-3, 0.5 * scale))
                taps[i].push_back({j, float(width / std::min(scale, src - lo))});
        }
    }
    return taps;
}

static void gray_area(const Byte *src, int w, int h, int ow, int oh, Byte *dst) {
#if defined(__AVX512VNNI__) && defined(__AVX512VBMI__)
    if (!gray_simd(src, 1, w, h, ow, oh, 1, dst))
        return;
#endif
    const auto wx = intervals(w, ow), wy = intervals(h, oh);
    std::vector<Byte> line(w);
    std::vector<float> temp(ow), sum(ow);
    int prev = -1;
    for (int y = 0; y < oh; ++y) {
        std::fill(sum.begin(), sum.end(), 0.f);
        for (const auto &v : wy[y]) {
            if (prev != v.index) {
                auto row = src + size_t(v.index) * w * 3;
                for (int i = 0; i < w; ++i) {
                    auto bgr = row + 3 * i;
                    line[i] = (3735 * bgr[0] + 19235 * bgr[1] + 9798 * bgr[2] + 16384) >> 15;
                }
                for (int x = 0; x < ow; ++x) {
                    float val = 0;
                    for (const auto &u : wx[x])
                        val += u.weight * line[u.index];
                    temp[x] = val;
                }
                prev = v.index;
            }
            for (int x = 0; x < ow; ++x)
                sum[x] += v.weight * temp[x];
        }
        for (int x = 0; x < ow; ++x)
            dst[y * ow + x] = Byte(std::clamp(std::lrint(sum[x]), 0L, 255L));
    }
}
