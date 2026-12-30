#pragma once

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#include <algorithm>
#include <vector>

#define GSV_V2_AVX512 __attribute__((target("avx512f,fma")))
namespace gsv_v2_cpu {

static inline bool available() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma");
}

// e^(-|x|) with a nonpositive exponent. Splitting ln(2) keeps the
// reduced argument accurate for the sigmoid even far from the origin.
GSV_V2_AVX512 static inline __m512 exp_negative(__m512 x) {
    x = _mm512_max_ps(_mm512_set1_ps(-88.f), x);
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504089f)),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(.693145751953125f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.4286067653e-6f), r);
    __m512 y = _mm512_set1_ps(1.f/5040);
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.f/720));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.f/120));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.f/24));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.f/6));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(.5f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.f));
    return _mm512_scalef_ps(y, n);
}

GSV_V2_AVX512 static inline __m512 signed_tanh_num(__m512 x, __m512 e) {
    __m512 y = _mm512_sub_ps(_mm512_set1_ps(1.f), e);
    return _mm512_mask_sub_ps(y, _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_LT_OQ),
                               _mm512_setzero_ps(), y);
}

static inline unsigned lanes(int left) {
    return left >= 16 ? 0xffffu : (1u << left) - 1;
}

// tanh(a) * sigmoid(b), with the broadcast speaker condition and both
// denominators folded into the same pass over the WaveNet output.
GSV_V2_AVX512 static void gate(const float * x, const float * cond, float * out,
                              int T, int C, int ith, int nth) {
    const auto one = _mm512_set1_ps(1.f);
    for (int c = ith; c < C; c += nth) {
        auto ca = _mm512_set1_ps(cond[c]);
        auto cb = _mm512_set1_ps(cond[c+C]);
        for (int t = 0; t < T; t += 16) {
            const __mmask16 m = lanes(T-t);
            const size_t i = (size_t)c*T + t;
            auto a = _mm512_add_ps(ca, _mm512_maskz_loadu_ps(m, x+i));
            auto b = _mm512_add_ps(cb, _mm512_maskz_loadu_ps(m, x+i+(size_t)C*T));
            auto u = exp_negative(_mm512_mul_ps(_mm512_set1_ps(-2.f), _mm512_abs_ps(a)));
            auto v = exp_negative(_mm512_sub_ps(_mm512_setzero_ps(), _mm512_abs_ps(b)));
            auto num = signed_tanh_num(a, u);
            num = _mm512_mask_mul_ps(num, _mm512_cmp_ps_mask(b, _mm512_setzero_ps(), _CMP_LT_OQ), num, v);
            auto den = _mm512_mul_ps(_mm512_add_ps(u, one), _mm512_add_ps(v, one));
            _mm512_mask_storeu_ps(out+i, m, _mm512_div_ps(num, den));
        }
    }
}

// The final one-channel filter can convolve along time directly. Only
// signal boundaries use zero padding. Each tile reads its own real halo.
GSV_V2_AVX512 static void post(const float * x, const float * w, float bias, float * out,
                              int T, int C, int ith, int nth) {
    constexpr int tile = 1024;
    alignas(64) float y[tile], z[tile+32];
    const auto zero = _mm512_setzero_ps();
    const auto mean = _mm512_set1_ps(1.f/3.f);
    const auto slope = _mm512_set1_ps(.01f);
    for (int base = ith*tile; base < T; base += nth*tile) {
        const int n = std::min(tile, T-base);
        const int start = std::max(0, base-3);
        const int count = std::min(T, base+n+3) - start;
        const int pad = start - (base-3);
        std::fill_n(y, tile, bias);
        for (int c = 0; c < C; ++c) {
            const float * row = x+(size_t)c*T+start;
            std::fill_n(z, pad, 0.f);
            for (int i = 0; i < count; i += 16) {
                auto a = _mm512_mul_ps(_mm512_maskz_loadu_ps(lanes(count-i), row+i), mean);
                auto v = _mm512_mask_mul_ps(a, _mm512_cmp_ps_mask(a, zero, _CMP_LT_OQ), a, slope);
                _mm512_storeu_ps(z+pad+i, v);
            }
            std::fill(z+pad+count, z+((n+15)&~15)+6, 0.f);
            __m512 filter[7];
            for (int k = 0; k < 7; ++k) filter[k] = _mm512_set1_ps(w[7*c+k]);
            for (int i = 0; i < n; i += 16) {
                auto a = _mm512_load_ps(y+i);
                for (int k = 0; k < 7; ++k) a = _mm512_fmadd_ps(filter[k], _mm512_loadu_ps(z+i+k), a);
                _mm512_store_ps(y+i, a);
            }
        }
        for (int i = 0; i < n; i += 16) {
            auto a = _mm512_load_ps(y+i);
            auto u = exp_negative(_mm512_mul_ps(_mm512_set1_ps(-2.f), _mm512_abs_ps(a)));
            auto v = _mm512_div_ps(signed_tanh_num(a, u), _mm512_add_ps(u, _mm512_set1_ps(1.f)));
            _mm512_mask_storeu_ps(out+base+i, lanes(n-i), v);
        }
    }
}

namespace flow_impl {
// Each vector holds 16 independent tiles along the time dimension.
// Process two vectors and eight outputs per multiply-accumulate loop.
constexpr int V = 2, O = 8, C = 192;
// F(4,5) with interpolation points 0,+-1,+-2,+-0.5,infinity.
// Each lane transforms four adjacent output times.
GSV_V2_AVX512 static void transform(const float * x, float * dst, int T, int first, int blocks) {
    auto r = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60);
    auto one = _mm512_set1_ps(1.f);
    auto quarter = _mm512_set1_ps(.25f);
    auto half = _mm512_set1_ps(.5f);
    auto two = _mm512_set1_ps(2.f);
    auto four = _mm512_set1_ps(4.f);
    for (int b = 0; b < blocks; ++b)
        for (int t = 0; t < V; ++t) {
            const int st = first + (b * V + t) * 64 - 2;
            __m512i id[8];
            __mmask16 mask[8];
            for (int p = 0; p < 8; ++p) {
                id[p] = _mm512_add_epi32(r, _mm512_set1_epi32(st + p));
                mask[p] = _mm512_cmplt_epu32_mask(id[p], _mm512_set1_epi32(T));
            }
            for (int c = 0; c < C; ++c) {
                auto * base = x + (size_t)c * T;
                __m512 a[8], u[8];
                for (int p = 0; p < 8; ++p)
                    a[p] = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), mask[p], id[p], base, 4);
                for (int j = 0; j < 2; ++j) {
                    auto lo = a[2 - j], hi = a[4 - j], end = a[6 - j];
                    auto z = _mm512_fmadd_ps(_mm512_sub_ps(a[2 + j], a[4 + j]), _mm512_set1_ps(5.25f),
                                             _mm512_sub_ps(a[6 + j], a[j]));
                    u[j ? 7 : 0] = z;
                    auto p = _mm512_fmadd_ps(lo, one, _mm512_fnmadd_ps(hi, _mm512_set1_ps(4.25f), end));
                    auto q = _mm512_fmadd_ps(lo, quarter, _mm512_fnmadd_ps(hi, _mm512_set1_ps(1.25f), end));
                    auto v = _mm512_fmadd_ps(lo, four, _mm512_fnmadd_ps(hi, _mm512_set1_ps(5.f), end));
                    if (j == 0) {
                        u[1] = p;
                        u[3] = q;
                        u[5] = v;
                    } else {
                        u[2] = _mm512_sub_ps(u[1], p);
                        u[1] = _mm512_add_ps(u[1], p);
                        u[4] = _mm512_fnmadd_ps(q, two, u[3]);
                        u[3] = _mm512_fmadd_ps(q, two, u[3]);
                        u[6] = _mm512_fnmadd_ps(v, half, u[5]);
                        u[5] = _mm512_fmadd_ps(v, half, u[5]);
                    }
                }
                for (int i = 0; i < 8; ++i) _mm512_storeu_ps(dst + (((b * 8 + i) * C + c) * V + t) * 16, u[i]);
            }
        }
}

GSV_V2_AVX512 static void weights(const float * w, float * dst) {
    for (int j = 0; j < O; ++j) {
        for (int c = 0; c < C; ++c) {
            auto * p = w + (j * C + c) * 5;
            float g0 = p[0], g1 = p[1], g2 = p[2], g3 = p[3], g4 = p[4];
            float a = g0 + g2 + g4, b = g1 + g3;
            float d = g0 + 4 * g2 + 16 * g4, e = 2 * g1 + 8 * g3;
            float v = 16 * g0 + 4 * g2 + g4, h = 8 * g1 + 2 * g3;
            auto * q = dst + c * O + j;
            q[0] = -g0;
            q[C * O] = (-2.f / 9) * (a + b);
            q[2 * C * O] = (-2.f / 9) * (a - b);
            q[3 * C * O] = (1.f / 90) * (d + e);
            q[4 * C * O] = (1.f / 90) * (d - e);
            q[5 * C * O] = (2.f / 45) * (v + h);
            q[6 * C * O] = (2.f / 45) * (v - h);
            q[7 * C * O] = g4;
        }
    }
}

GSV_V2_AVX512 static __attribute__((noinline)) void
evaluate(const float * x, const float * w, const float * bias, float * out, int T, int st) {
    __m512 y[8][O][V];
    for (int i = 0; i < 8; ++i) {
        __m512 acc[O][V] = {};
        const float * src = x + i * C * V * 16;
        auto * a = w + i * C * O;
        for (int c = 0; c < C; ++c, src += V * 16, a += O) {
            __m512 tmp[V];
#pragma GCC unroll 2
            for (int t = 0; t < V; ++t) tmp[t] = _mm512_loadu_ps(src + t * 16);
#pragma GCC unroll 8
            for (int o = 0; o < O; ++o) {
                const auto b = _mm512_set1_ps(a[o]);
#pragma GCC unroll 2
                for (int t = 0; t < V; ++t) acc[o][t] = _mm512_fmadd_ps(b, tmp[t], acc[o][t]);
            }
        }
        for (int o = 0; o < O; ++o)
            for (int t = 0; t < V; ++t) y[i][o][t] = acc[o][t];
    }
    auto r = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60);
    for (int o = 0; o < O; ++o)
        for (int t = 0; t < V; ++t) {
            const auto bi = _mm512_set1_ps(bias[o]);
            auto u = _mm512_add_ps(y[1][o][t], y[2][o][t]);
            auto v = _mm512_add_ps(y[3][o][t], y[4][o][t]);
            auto z = _mm512_add_ps(y[5][o][t], y[6][o][t]);
            auto a = _mm512_sub_ps(y[1][o][t], y[2][o][t]);
            auto b = _mm512_sub_ps(y[3][o][t], y[4][o][t]);
            auto d = _mm512_sub_ps(y[5][o][t], y[6][o][t]);
            __m512 res[4];
            res[0] = _mm512_add_ps(_mm512_add_ps(u, y[0][o][t]), _mm512_add_ps(v, z));
            res[1] = _mm512_fmadd_ps(_mm512_set1_ps(.5f), d, _mm512_fmadd_ps(_mm512_set1_ps(2.f), b, a));
            res[2] = _mm512_fmadd_ps(_mm512_set1_ps(.25f), z, _mm512_fmadd_ps(_mm512_set1_ps(4.f), v, u));
            res[3] = _mm512_add_ps(_mm512_fmadd_ps(_mm512_set1_ps(.125f), d, a),
                                   _mm512_fmadd_ps(_mm512_set1_ps(8.f), b, y[7][o][t]));
            for (int j = 0; j < 4; ++j) {
                const auto ids = _mm512_add_epi32(r, _mm512_set1_epi32(st + 64 * t + j));
                const auto m = _mm512_cmplt_epi32_mask(ids, _mm512_set1_epi32(T));
                _mm512_mask_i32scatter_ps(out + (size_t)o * T, m, ids, _mm512_add_ps(bi, res[j]), 4);
            }
        }
}

} // namespace flow_impl

// Each task owns groups of eight output channels. Reuse the transformed
// weights across at most 768 frames to bound scratch space even in long books.
GSV_V2_AVX512 static void flow_in(const float * x, const float * w, const float * bias, float * out, int T,
                                  int ith, int nth) {
    using namespace flow_impl;
    const int blocks = (T + V * 64 - 1) / (64 * V);
    constexpr int span = 6;
    const size_t per_block = (size_t)C * V * 8 * 16;
    std::vector<float> tmp(per_block * std::min(blocks, span) + 8 * O * C);
    float *wf = tmp.data(), *xp = wf + 8 * O * C;
    for (int b = 0; b < blocks; b += span) {
        const int n = std::min(span, blocks - b);
        transform(x, xp, T, b * 64 * V, n);
        for (int o = ith * O; o < 2 * C; o += nth * O) {
            weights(w + o * C * 5, wf);
            for (int q = 0; q < n; ++q)
                evaluate(xp + q * per_block, wf, bias + o, out + (size_t)o * T, T, (b + q) * 64 * V);
        }
    }
}

} // namespace gsv_v2_cpu
#endif
