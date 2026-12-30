#include "gsv_encp.h"
#include "gsv_device.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "gsv_gguf_slice.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define GSV_ENCP_FAST_X86 1
#else
#define GSV_ENCP_FAST_X86 0
#endif

// enc_p (V5 TextEncoder + MRTE)
//   ssl_proj (1x1 conv 768→192) → Encoder×3 → text_embedding(732→192) → Encoder×6
//   MRTE (c_pre 192→512 → cross-attn heads=4 dk=128 + cpre 残差 + ge → c_post 512→192)
//   Encoder×3 → proj (1x1 conv 192→384) → split m/logs
// Encoder 层 = rel-pos MHA (heads=2, dk=96, window=4) post-LN + ConvFFN(k=3, ReLU) post-LN
//
// rel-pos (window=4, emb_rel_k/v [1, 2WIN+1, dk]) — torch _rel_to_abs/_abs_to_rel 的 ggml 复刻:
//   rel_logits[tq, w] = q[tq]·ek_pad[w] (1/√dk 缩放), ek_pad = emb_k 两侧 pad (T-WIN-1) 行零
//   scores[tq, ki] += _rel_to_abs(rel_logits);  out[tq, d] += _abs_to_rel(p) @ rel_v_pad
//   R = mul_mat(ek, qh) → [WIN2, T] (elem[w, tq]); concat 零 → x_g [2T-1, T]
//     ggml elem(w, tq) = flat[w + tq*(2T-1)] = torch 行主 x[tq, w] ✓
//   _rel_to_abs: concat 尾 1 列零 → flatten → concat 尾 T-1 零 → reshape [2T-1, T+1]
//     → view_2d(T, T, nb1=(2T-1)*4, off=(T-1)*4) → elem[i0, i1] = flat[T-1+i0+i1*(2T-1)]
//     实测 elem == torch rel[tq=i0, ki=i1] → 直接与 sc (同布局) 相加 ✓
//   _abs_to_rel: p (contig [T,T], flat = torch 行主) → reshape [2T-1, T] (含尾 pad 1 列?)
//     → flatten → concat 头 T 零 → reshape [2T, T] → view(2T-1, T, nb1=2T*4, off=4)
//     → elem[w, tq] = flat[1 + w + tq*2T] = torch rw[tq, w] ✓
//   evp = cont(transpose(emb_v)) 两侧 concat 零 → [2T-1, dk] 稠密 (mul_mat src0 需稠密)
//   out_v = mul_mat(evp, rw) → [dk, T] (elem[d, tq]) 加到 oh ✓
// 零常量张量: ggml_new_tensor + set_input, 每次 encode 前清零 (名字 zero_* , build 后枚举).
// mul_mat 的 src0 必须稠密行主 (llamafile 假设) — 头切片/转置先 cont;
// emb 张量 ne=[dk, WIN2] flat[d + w*dk] 恰是 mul_mat 所需 [K=dk, M] 布局 ✓.
// 层内张量布局: x [C, T] 列主 (mul_mat 友好); FFN 内部临时转 t 主.
// split m/logs: stats [384, T] 的 view 非连续 (nb1=384*4), 必须 cont 后取回.

static const int HID = 192, FLT = 768, NHEAD = 2, DK = 96;
static const int WIN = 4, K_FFN = 3;
static const int N_SSL = 3, N_TXT = 6, N_E2 = 3;

// Optional GSV_FAST_ENCP=1 CPU path (Linux x86_64, AVX512F/DQ/BW/VL).
// Custom op: q,k,v [HID,T] + F32 rel_k,rel_v [DK,2*WIN+1] -> fused rel-pos
// attention output [HID,T]. Full-length qk/pv stay full; rel_k/rel_v are
// applied only for |ki-tq| <= WIN. No O(T^2) graph/backend tensor is created.
#if GSV_ENCP_FAST_X86
#define GSV_ENCP_AVX512_ATTR __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx2,fma")))

// exp(x) for x <= 0, degree-7 Taylor after range reduction by ln(2).
GSV_ENCP_AVX512_ATTR __attribute__((always_inline))
static inline __m512 gsv_fast_exp512_neg(__m512 x) {
    x = _mm512_max_ps(x, _mm512_set1_ps(-80.0f));
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2   = _mm512_set1_ps(0.6931471805599453f);
    __m512 fx = _mm512_mul_ps(x, log2e);
    __m512i n = _mm512_cvtps_epi32(fx);
    __m512 z  = _mm512_cvtepi32_ps(n);
    __m512 r  = _mm512_fnmadd_ps(z, ln2, x);
    __m512 p  = _mm512_set1_ps(1.0f / 5040.0f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 720.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    __m512i pow2i = _mm512_slli_epi32(_mm512_add_epi32(n, _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(pow2i));
}

GSV_ENCP_AVX512_ATTR __attribute__((always_inline))
static inline void gsv_softmax_row512(float * s, int n) {
    __m512 mx = _mm512_set1_ps(-__builtin_inff());
    int i = 0;
    for (; i + 16 <= n; i += 16)
        mx = _mm512_max_ps(mx, _mm512_loadu_ps(s + i));
    if (i < n) {
        const int rem = n - i;
        const __mmask16 m = (__mmask16) ((1u << rem) - 1u);
        mx = _mm512_max_ps(mx, _mm512_mask_loadu_ps(_mm512_set1_ps(-__builtin_inff()), m, s + i));
    }
    const __m512 maxb = _mm512_set1_ps(_mm512_reduce_max_ps(mx));
    __m512 sumv = _mm512_setzero_ps();
    i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 e = gsv_fast_exp512_neg(_mm512_sub_ps(_mm512_loadu_ps(s + i), maxb));
        _mm512_storeu_ps(s + i, e);
        sumv = _mm512_add_ps(sumv, e);
    }
    if (i < n) {
        const int rem = n - i;
        const __mmask16 m = (__mmask16) ((1u << rem) - 1u);
        __m512 e = gsv_fast_exp512_neg(_mm512_sub_ps(_mm512_maskz_loadu_ps(m, s + i), maxb));
        e = _mm512_maskz_mov_ps(m, e);
        _mm512_mask_storeu_ps(s + i, m, e);
        sumv = _mm512_add_ps(sumv, e);
    }
    const __m512 invv = _mm512_set1_ps(1.0f / _mm512_reduce_add_ps(sumv));
    i = 0;
    for (; i + 16 <= n; i += 16)
        _mm512_storeu_ps(s + i, _mm512_mul_ps(_mm512_loadu_ps(s + i), invv));
    if (i < n) {
        const int rem = n - i;
        const __mmask16 m = (__mmask16) ((1u << rem) - 1u);
        __m512 v = _mm512_mul_ps(_mm512_maskz_loadu_ps(m, s + i), invv);
        _mm512_mask_storeu_ps(s + i, m, v);
    }
}

// GGML custom op callback: dst [HID,T]; srcs: q,k,v [HID,T], ek,ev [DK,WIN2].
GSV_ENCP_AVX512_ATTR
static void gsv_fast_rel_mha_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) userdata;
    const ggml_tensor * qt = dst->src[0];
    const ggml_tensor * kt = dst->src[1];
    const ggml_tensor * vt = dst->src[2];
    const ggml_tensor * ekt = dst->src[3];
    const ggml_tensor * evt = dst->src[4];
    const float * q = (const float *) qt->data;
    const float * k = (const float *) kt->data;
    const float * v = (const float *) vt->data;
    const float * ek = (const float *) ekt->data;
    const float * ev = (const float *) evt->data;
    float * out = (float *) dst->data;
    const int T = (int) dst->ne[1];
    if (T <= 0) return;
    const float scale = 1.0f / std::sqrt((float) DK);
    const int blocks = (T + 3) / 4;
    const int b0 = (int) ((int64_t) blocks * ith / nth);
    const int b1 = (int) ((int64_t) blocks * (ith + 1) / nth);
    if (b0 >= b1) return;
    std::vector<float> scores_buf((size_t) 4 * (size_t) T);
    float * scores = scores_buf.data();

    for (int b = b0; b < b1; ++b) {
        const int t00 = b * 4;
        const int nq = (T - t00) < 4 ? (T - t00) : 4;
        for (int h = 0; h < NHEAD; ++h) {
            const int hoff = h * DK;
            __m512 qv[4][6];
            for (int j = 0; j < 4; ++j) {
                if (j < nq) {
                    const float * qp = q + (size_t) (t00 + j) * HID + hoff;
                    #pragma GCC unroll 6
                    for (int c = 0; c < 6; ++c) qv[j][c] = _mm512_loadu_ps(qp + c * 16);
                } else {
                    #pragma GCC unroll 6
                    for (int c = 0; c < 6; ++c) qv[j][c] = _mm512_setzero_ps();
                }
            }
            float relk[4][2 * WIN + 1];
            for (int j = 0; j < nq; ++j) {
                for (int w = 0; w < 2 * WIN + 1; ++w) {
                    const float * ep = ek + (size_t) w * DK;
                    __m512 a = _mm512_setzero_ps();
                    #pragma GCC unroll 6
                    for (int c = 0; c < 6; ++c)
                        a = _mm512_fmadd_ps(qv[j][c], _mm512_loadu_ps(ep + c * 16), a);
                    relk[j][w] = scale * _mm512_reduce_add_ps(a);
                }
            }
            float * s0 = scores;
            float * s1 = scores + T;
            float * s2 = scores + 2 * T;
            float * s3 = scores + 3 * T;
            for (int ki = 0; ki < T; ++ki) {
                const float * kp = k + (size_t) ki * HID + hoff;
                __m512 a0 = _mm512_setzero_ps();
                __m512 a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps();
                __m512 a3 = _mm512_setzero_ps();
                #pragma GCC unroll 6
                for (int c = 0; c < 6; ++c) {
                    __m512 kv = _mm512_loadu_ps(kp + c * 16);
                    a0 = _mm512_fmadd_ps(qv[0][c], kv, a0);
                    a1 = _mm512_fmadd_ps(qv[1][c], kv, a1);
                    a2 = _mm512_fmadd_ps(qv[2][c], kv, a2);
                    a3 = _mm512_fmadd_ps(qv[3][c], kv, a3);
                }
                s0[ki] = scale * _mm512_reduce_add_ps(a0);
                s1[ki] = scale * _mm512_reduce_add_ps(a1);
                s2[ki] = scale * _mm512_reduce_add_ps(a2);
                s3[ki] = scale * _mm512_reduce_add_ps(a3);
            }
            for (int j = 0; j < nq; ++j) {
                float * sj = scores + j * T;
                const int tq = t00 + j;
                for (int w = 0; w < 2 * WIN + 1; ++w) {
                    const int ki = tq + (w - WIN);
                    if (ki >= 0 && ki < T) sj[ki] += relk[j][w];
                }
                gsv_softmax_row512(sj, T);
            }
            __m512 o[4][6];
            for (int j = 0; j < 4; ++j)
                #pragma GCC unroll 6
                for (int c = 0; c < 6; ++c) o[j][c] = _mm512_setzero_ps();
            for (int ki = 0; ki < T; ++ki) {
                const float * vp = v + (size_t) ki * HID + hoff;
                const __m512 p0 = _mm512_set1_ps(s0[ki]);
                const __m512 p1 = _mm512_set1_ps(s1[ki]);
                const __m512 p2 = _mm512_set1_ps(s2[ki]);
                const __m512 p3 = _mm512_set1_ps(s3[ki]);
                #pragma GCC unroll 6
                for (int c = 0; c < 6; ++c) {
                    __m512 vv = _mm512_loadu_ps(vp + c * 16);
                    o[0][c] = _mm512_fmadd_ps(p0, vv, o[0][c]);
                    o[1][c] = _mm512_fmadd_ps(p1, vv, o[1][c]);
                    o[2][c] = _mm512_fmadd_ps(p2, vv, o[2][c]);
                    o[3][c] = _mm512_fmadd_ps(p3, vv, o[3][c]);
                }
            }
            for (int j = 0; j < nq; ++j) {
                float * sj = scores + j * T;
                const int tq = t00 + j;
                for (int w = 0; w < 2 * WIN + 1; ++w) {
                    const int ki = tq + (w - WIN);
                    if (ki >= 0 && ki < T) {
                        const __m512 pv = _mm512_set1_ps(sj[ki]);
                        const float * ep = ev + (size_t) w * DK;
                        #pragma GCC unroll 6
                        for (int c = 0; c < 6; ++c)
                            o[j][c] = _mm512_fmadd_ps(pv, _mm512_loadu_ps(ep + c * 16), o[j][c]);
                    }
                }
            }
            for (int j = 0; j < nq; ++j) {
                float * op = out + (size_t) (t00 + j) * HID + hoff;
                #pragma GCC unroll 6
                for (int c = 0; c < 6; ++c)
                    _mm512_storeu_ps(op + c * 16, o[j][c]);
            }
        }
    }
}
#endif

struct gsv_encp::impl {
    ggml_backend_t backend = nullptr;
    ggml_backend_t s_back = nullptr;
    gguf_context * gf = nullptr;
    ggml_context * wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;

    ggml_context * gctx = nullptr;
    ggml_cgraph  * g = nullptr;
    ggml_gallocr_t galloc = nullptr;
    int T = 0, NT = 0;
    ggml_tensor * t_y = nullptr;     // [768, T]
    ggml_tensor * t_text = nullptr;  // I32 [NT]
    ggml_tensor * t_ge = nullptr;    // [512]
    ggml_tensor * t_m = nullptr;     // [192, T]
    ggml_tensor * t_logs = nullptr;  // [192, T]
    ggml_tensor * t_ym = nullptr;    // [192, T] proj 之前的 encoder2 输出 (喂 bridge)

    int n_threads = 0;
    bool verbose = false;
    bool low_ram = false;
    bool fast_cpu = false;   // GSV_FAST_ENCP=1 on Linux x86_64 CPU with AVX512F/DQ/BW/VL

    void release_graph() {
        if (galloc) ggml_gallocr_free(galloc);
        if (gctx) ggml_free(gctx);
        galloc = nullptr; gctx = nullptr; g = nullptr;
        t_y = t_text = t_ge = t_m = t_logs = t_ym = nullptr;
        T = NT = 0;
    }

    ggml_tensor * need(const char * n) const {
        ggml_tensor * t = ggml_get_tensor(wctx, n);
        if (!t) { fprintf(stderr, "[gsv_encp] missing %s\n", n); abort(); }
        return t;
    }

    // 自定义 LayerNorm: x [C, T] 沿通道 (ne0) 归一; gamma/beta [C]
    ggml_tensor * lnc(ggml_context * c, ggml_tensor * x, const char * base) {
        char wn[192], bn[192];
        snprintf(wn, sizeof(wn), "%s.gamma", base);
        snprintf(bn, sizeof(bn), "%s.beta", base);
        return ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-5f), need(wn)), need(bn));
    }

    // rel-pos MHA 自注意力: x [HID, T] → 输出 [HID, T]
    std::string zname(const char * what, const char * seg, int li) {
        static char buf[96];
        snprintf(buf, sizeof(buf), "zero_%s_%s_%d", seg, what, li);
        for (char * q = buf; *q; q++) if (*q == '.') *q = '_';
        return std::string(buf);
    }

    ggml_tensor * rel_mha(ggml_context * c, ggml_tensor * x, int T, const char * seg, int li) {
        char nm[192];
        auto W1 = [&](const char * what) {
            snprintf(nm, sizeof(nm), "%s.attn_layers.%d.%s", seg, li, what);
            return need(nm);
        };
        ggml_tensor * q = ggml_add(c, ggml_mul_mat(c, ggml_reshape_2d(c, W1("conv_q.weight"), HID, HID), x), W1("conv_q.bias"));
        ggml_tensor * k = ggml_add(c, ggml_mul_mat(c, ggml_reshape_2d(c, W1("conv_k.weight"), HID, HID), x), W1("conv_k.bias"));
        ggml_tensor * v = ggml_add(c, ggml_mul_mat(c, ggml_reshape_2d(c, W1("conv_v.weight"), HID, HID), x), W1("conv_v.bias"));
        const float scale = 1.0f / std::sqrt((float) DK);

        ggml_tensor * attn_cat = nullptr;
#if GSV_ENCP_FAST_X86
        if (fast_cpu) {
            ggml_tensor * ek = W1("emb_rel_k");
            ggml_tensor * ev = W1("emb_rel_v");
            if (ek->type != GGML_TYPE_F32) ek = ggml_cast(c, ek, GGML_TYPE_F32);
            if (ev->type != GGML_TYPE_F32) ev = ggml_cast(c, ev, GGML_TYPE_F32);
            const bool ok =
                q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32 &&
                q->nb[0] == sizeof(float) && q->nb[1] == (size_t) HID * sizeof(float) &&
                k->nb[0] == sizeof(float) && k->nb[1] == (size_t) HID * sizeof(float) &&
                v->nb[0] == sizeof(float) && v->nb[1] == (size_t) HID * sizeof(float) &&
                ek->type == GGML_TYPE_F32 && ev->type == GGML_TYPE_F32 &&
                ek->ne[0] == DK && ek->ne[1] == 2 * WIN + 1 &&
                ev->ne[0] == DK && ev->ne[1] == 2 * WIN + 1 &&
                ek->nb[0] == sizeof(float) && ek->nb[1] == (size_t) DK * sizeof(float) &&
                ev->nb[0] == sizeof(float) && ev->nb[1] == (size_t) DK * sizeof(float);
            if (ok) {
                ggml_tensor * args[5] = { q, k, v, ek, ev };
                attn_cat = ggml_custom_4d(c, GGML_TYPE_F32, HID, T, 1, 1,
                                          args, 5, gsv_fast_rel_mha_op,
                                          GGML_N_TASKS_MAX, nullptr);
                return ggml_add(c, ggml_mul_mat(c,
                        ggml_reshape_2d(c, W1("conv_o.weight"), HID, HID), attn_cat), W1("conv_o.bias"));
            }
        }
#endif
        const bool dbg = getenv("GSV_ENCP_DEBUG") && strcmp(seg, "enc_p.encoder_ssl") == 0 && li == 0;
        for (int h = 0; h < NHEAD; h++) {
            const size_t off = (size_t) h * DK * 4;
            ggml_tensor * qh = ggml_cont(c, ggml_view_2d(c, q, DK, T, (size_t) HID * 4, off));
            ggml_tensor * kh = ggml_cont(c, ggml_view_2d(c, k, DK, T, (size_t) HID * 4, off));
            ggml_tensor * vh = ggml_cont(c, ggml_view_2d(c, v, DK, T, (size_t) HID * 4, off));
            // 主 scores [T_ki, T_tq]
            ggml_tensor * sc = ggml_scale(c, ggml_mul_mat(c, kh, qh), scale);
            // rel_k: torch _rel_to_abs 复刻 — 见文件头注释
            ggml_tensor * ek = W1("emb_rel_k");   // ne=(DK, 2WIN+1) F32, flat[d + w*DK]
            // Short sequences (T <= WIN): the original pad width T-WIN-1 is negative. torch's
            // _get_relative_embeddings clamps it to 0 and slices the embedding instead, so take
            // the [WIN+1-T, WIN+1-T+2T-1) row window here and skip the zero padding.
            const bool short_seq = (T <= WIN + 1);
            const int rel_off = short_seq ? (WIN + 1 - T) : 0;
            ggml_tensor * ek_use = ek;
            if (short_seq) {
                ek_use = ggml_cont(c, ggml_view_2d(c, ek, DK, 2 * T - 1, ek->nb[1],
                                                   (size_t) rel_off * ek->nb[1]));
            }
            // R = mul_mat(ek, qh): ek flat[d + w*DK] = [K=dk, M=win2] mul_mat 布局 (a[i=w, l=d])
            ggml_tensor * R = ggml_scale(c, ggml_mul_mat(c, ek_use, qh), scale); // [WIN2, T]: R[w, tq]
            // pad 两侧 (T-WIN-1) 行零 → x_g [2T-1, T] (torch 行主 x[tq, w])
            ggml_tensor * xg;
            if (short_seq) {
                xg = R;                                                      // [2T-1, T], no pad
            } else {
                ggml_tensor * zl = ggml_new_tensor_2d(c, GGML_TYPE_F32, T - WIN - 1, T);
                ggml_set_name(zl, zname("zl", seg, li).c_str()); ggml_set_input(zl);
                xg = ggml_concat(c, zl, ggml_concat(c, R, zl, 0), 0);        // [2T-1, T]
            }
            // _rel_to_abs: pad 尾 1 → flatten → pad 尾 T-1 → reshape [2T-1, T+1] → [:T, T-1:]
            ggml_tensor * z1 = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, T);
            ggml_set_name(z1, zname("z1", seg, li).c_str()); ggml_set_input(z1);
            ggml_tensor * flat = ggml_reshape_1d(c, ggml_concat(c, xg, z1, 0), (int64_t) T * 2 * T);
            ggml_tensor * flat2 = flat;
            if (T > 1) {
                ggml_tensor * z2 = ggml_new_tensor_1d(c, GGML_TYPE_F32, T - 1);
                ggml_set_name(z2, zname("z2", seg, li).c_str()); ggml_set_input(z2);
                flat2 = ggml_concat(c, flat, z2, 0);
            }
            ggml_tensor * rs = ggml_reshape_2d(c, flat2, 2 * T - 1, T + 1);
            ggml_tensor * A = ggml_view_2d(c, rs, T, T, (size_t)(2 * T - 1) * 4, (size_t)(T - 1) * 4);
            // numpy dump [i,j] = ggml elem(i0=j, i1=i) = [tq=i, ki=j]; 实测 A == torch rel([tq,ki]) ✓
            A = ggml_cont(c, A);                                                 // [ki, tq]
            sc = ggml_add(c, sc, A);
            ggml_tensor * p = ggml_soft_max(c, sc);
            if (dbg) {
                ggml_set_output(qh); ggml_set_name(qh, "dbg_qh0");
                ggml_set_output(kh); ggml_set_name(kh, "dbg_kh0");
                ggml_set_output(vh); ggml_set_name(vh, "dbg_vh0");
                ggml_set_output(sc); ggml_set_name(sc, "dbg_sc_h0");
                ggml_set_output(A);  ggml_set_name(A, "dbg_A");
            }
            // rel_v: rw = _abs_to_rel(p), out += rw @ rel_v_pad — 见文件头注释
            // emb_rel_v 可能被量化为 F16/Q8_0, 这里 cast 回 F32 再 concat (拼接要求同类型)
            ggml_tensor * ev = ggml_cast(c, W1("emb_rel_v"), GGML_TYPE_F32);     // [DK, WIN2] F32
            // rel_v_pad: 两侧 pad (T-WIN-1) 行零 → evp ne=[2T-1, DK]:
            // mul_mat(a=evp, b=rw): a[i=d, l=w'] = flat[l + i*(2T-1)] = flat[w' + d*(2T-1)]
            // → evp[e0=w', e1=d]?? a ne=[K=2T-1, M=DK]: flat[l + i*K]: i=d, l=w' → flat[w' + d*(2T-1)]
            // evT [WIN2, DK] flat[w + d*WIN2]: concat 沿 ne0 pad 后 ne=[2T-1, DK] 
            // flat[w' + d*(2T-1)] 其中中心区 = evT flat[w + d*9] → w' 平移后: 
            // concat(z, evT, z, 0) 在 ne0 方向拼接: 每行 d 的 [zeros; ev 行; zeros] → flat[w' + d*(2T-1)] ✓
            ggml_tensor * evT = ggml_cont(c, ggml_transpose(c, ev));             // [WIN2, DK] 真实重排
            ggml_tensor * evp;
            if (short_seq) {
                // same slice as rel_k: rows [rel_off, rel_off + 2T-1) of evT, no zero padding
                evp = ggml_cont(c, ggml_view_2d(c, evT, 2 * T - 1, DK, evT->nb[1],
                                                (size_t) rel_off * evT->nb[1]));
            } else {
                ggml_tensor * zp2 = ggml_new_tensor_2d(c, GGML_TYPE_F32, T - WIN - 1, DK);
                ggml_set_name(zp2, zname("zp2", seg, li).c_str()); ggml_set_input(zp2);
                evp = ggml_concat(c, zp2, ggml_concat(c, evT, zp2, 0), 0);   // [2T-1, DK] cont
            }
            // p flat[ki + tq*T] = torch p_t[tq, ki] 行主 flat[tq*T + ki] ✓ 直接复刻
            // _abs_to_rel: pad right (T-1) → flatten → pad left T → reshape [2T, T] → [:, 1:]
            ggml_tensor * padded = p;
            if (T > 1) {
                ggml_tensor * zp = ggml_new_tensor_2d(c, GGML_TYPE_F32, T - 1, T);
                ggml_set_name(zp, zname("zp", seg, li).c_str()); ggml_set_input(zp);
                padded = ggml_concat(c, p, zp, 0);
            }
            ggml_tensor * flatp = ggml_reshape_1d(c, padded, (int64_t) T * (2 * T - 1));
            ggml_tensor * z3 = ggml_new_tensor_1d(c, GGML_TYPE_F32, T);
            ggml_set_name(z3, zname("z3", seg, li).c_str()); ggml_set_input(z3);
            ggml_tensor * flatp2 = ggml_concat(c, z3, flatp, 0);                 // [T*2T]
            ggml_tensor * rsp = ggml_reshape_2d(c, flatp2, 2 * T, T);            // [2T, T]
            ggml_tensor * rw = ggml_view_2d(c, rsp, 2 * T - 1, T, (size_t)(2 * T) * 4, 4);
            rw = ggml_cont(c, rw);                                               // [w, tq]
            ggml_tensor * vhT = ggml_cont(c, ggml_permute(c, vh, 1, 0, 2, 3));   // [T_ki, dk] 稠密
            ggml_tensor * ov = ggml_mul_mat(c, evp, rw);                         // [DK, T]
            ggml_tensor * oh = ggml_add(c, ggml_mul_mat(c, vhT, p), ov);         // [dk, T]
            if (dbg) { ggml_set_output(oh); ggml_set_name(oh, "dbg_oh_h0"); }
            attn_cat = attn_cat ? ggml_concat(c, attn_cat, oh, 0) : oh;
        }
        // conv_o (循环外: 对 concat 后的 [HID, T])
        return ggml_add(c, ggml_mul_mat(c, ggml_reshape_2d(c, W1("conv_o.weight"), HID, HID), attn_cat), W1("conv_o.bias"));
    }

    // k=3 same-pad ConvFFN: x [C, T] 列主 → 输出 [C, T]
    ggml_tensor * conv_ffn(ggml_context * c, ggml_tensor * x, const char * seg, int li) {
        // im2col_fast_1d 要求 b 的 ne = [T, IC, 1] (时间在 ne0)! 
        // x [C, T] 列主 → 转 t 主 [T, C] (cont, 一次拷贝)
        char n1w[192], n1b[192], n2w[192], n2b[192];
        snprintf(n1w, sizeof(n1w), "%s.ffn_layers.%d.conv_1.weight", seg, li);
        snprintf(n1b, sizeof(n1b), "%s.ffn_layers.%d.conv_1.bias", seg, li);
        snprintf(n2w, sizeof(n2w), "%s.ffn_layers.%d.conv_2.weight", seg, li);
        snprintf(n2b, sizeof(n2b), "%s.ffn_layers.%d.conv_2.bias", seg, li);
        ggml_tensor * xt = ggml_cont(c, ggml_permute(c, x, 1, 0, 2, 3));   // [T, C] (ne0=T)
        ggml_tensor * w1 = need(n1w);   // ne=[K, HID, FLT]
        if (fast_cpu) {
            ggml_tensor * w2 = need(n2w);
            auto fp32 = [&](ggml_tensor * t) { return t->type == GGML_TYPE_F32 ? t : ggml_cast(c, t, GGML_TYPE_F32); };
            ggml_tensor * a = ggml_conv_direct_1d(c,fp32(w1),xt,fp32(need(n1b)),K_FFN/2,1,0.f);
            ggml_tensor * y = ggml_conv_direct_1d(c,fp32(w2),ggml_relu(c,a),fp32(need(n2b)),K_FFN/2,1,0.f);
#ifdef GGML_CONV_DIRECT_1D_MIXED
            const char * mixed = getenv("GSV_ENCP_FFN");
            if (mixed && strcmp(mixed, "1") == 0) {
                ggml_conv_direct_1d_set_mixed(a);
                ggml_conv_direct_1d_set_mixed(y);
            }
#ifdef GGML_CPU_CONV_DIRECT_1D_FFN
            // With q8-fast, keep the encoder in FP32 unless explicitly
            // asked for BF16. GSV_ENCP_FFN=0 retains the direct reference.
            const char * filters = getenv("GSV_V2_FILTERS");
            if (!mixed && filters && strcmp(filters, "q8-fast") == 0) {
                ggml_cpu_conv_direct_1d_use_ffn(a);
                ggml_cpu_conv_direct_1d_use_ffn(y);
            }
#endif
#endif
            return ggml_cont(c,ggml_permute(c,y,1,0,2,3));
        }
        ggml_tensor * im = ggml_im2col_fast_1d(c, w1, xt, 1, K_FFN / 2, 1, GGML_TYPE_F32, 1);
        ggml_tensor * mm = ggml_mul_mat(c,
                ggml_reshape_2d(c, im, im->ne[0], im->ne[1] * im->ne[2]),
                ggml_reshape_2d(c, w1, w1->ne[0] * w1->ne[1], w1->ne[2]));
        // mm ne = (a.ne1=OL*N, b.ne1=OC)?? — conv_1d 的 result reshape [OL, OC, N] (ne0=OL)
        ggml_tensor * y = ggml_reshape_3d(c, mm, im->ne[1], w1->ne[2], im->ne[2]);   // [OL, OC, N]
        y = ggml_add(c, y, ggml_reshape_3d(c, need(n1b), 1, w1->ne[2], 1));
        y = ggml_relu(c, y);
        ggml_tensor * w2 = need(n2w);   // ne=[K, FLT, HID]
        ggml_tensor * im2 = ggml_im2col_fast_1d(c, w2, y, 1, K_FFN / 2, 1, GGML_TYPE_F32, 1);
        ggml_tensor * mm2 = ggml_mul_mat(c,
                ggml_reshape_2d(c, im2, im2->ne[0], im2->ne[1] * im2->ne[2]),
                ggml_reshape_2d(c, w2, w2->ne[0] * w2->ne[1], w2->ne[2]));
        ggml_tensor * o = ggml_reshape_3d(c, mm2, im2->ne[1], HID, im2->ne[2]);       // [OL, HID, N]
        o = ggml_add(c, o, ggml_reshape_3d(c, need(n2b), 1, HID, 1));
        // 回列主 [HID, T]
        o = ggml_cont(c, ggml_permute(c, o, 1, 0, 2, 3));
        return o;
    }

    // Encoder: n_layers 层
    ggml_tensor * encoder(ggml_context * c, ggml_tensor * x, int T, const char * seg, int n_layers) {
        for (int li = 0; li < n_layers; li++) {
            char base[160];
            ggml_tensor * y = rel_mha(c, x, T, seg, li);
            if (getenv("GSV_ENCP_DEBUG") && strcmp(seg, "enc_p.encoder_ssl") == 0) {
                ggml_set_output(y); ggml_set_name(y, (std::string("dbg_ssl_attn") + std::to_string(li)).c_str());
            }
            snprintf(base, sizeof(base), "%s.norm_layers_1.%d", seg, li);
            x = lnc(c, ggml_add(c, x, y), base);
            y = conv_ffn(c, x, seg, li);
            snprintf(base, sizeof(base), "%s.norm_layers_2.%d", seg, li);
            x = lnc(c, ggml_add(c, x, y), base);
        }
        return x;
    }

    // MRTE: cross-attn(hidden 512, heads 4, dk 128, 无 rel) + ssl 残差 + ge
    ggml_tensor * mrte(ggml_context * c, ggml_tensor * y, ggml_tensor * text_enc, ggml_tensor * ge, int T, int NT) {
        ggml_tensor * cpre = ggml_add(c,
                ggml_mul_mat(c, ggml_reshape_2d(c, need("enc_p.mrte.c_pre.weight"), 192, 512), y),
                need("enc_p.mrte.c_pre.bias"));                                    // [512, T]
        ggml_tensor * tpre = ggml_add(c,
                ggml_mul_mat(c, ggml_reshape_2d(c, need("enc_p.mrte.text_pre.weight"), 192, 512), text_enc),
                need("enc_p.mrte.text_pre.bias"));                                 // [512, NT]
        ggml_tensor * attn = nullptr;
        // cross_attention 内部还有 conv_q/k/v (对 cpre/tpre 各做 1x1, torch MHA.forward 里 conv_q(x)/conv_k(c))
        ggml_tensor * qall = ggml_add(c,
                ggml_mul_mat(c, ggml_reshape_2d(c, need("enc_p.mrte.cross_attention.conv_q.weight"), 512, 512), cpre),
                need("enc_p.mrte.cross_attention.conv_q.bias"));                   // [512, T]
        ggml_tensor * kall = ggml_add(c,
                ggml_mul_mat(c, ggml_reshape_2d(c, need("enc_p.mrte.cross_attention.conv_k.weight"), 512, 512), tpre),
                need("enc_p.mrte.cross_attention.conv_k.bias"));                   // [512, NT]
        ggml_tensor * vall = ggml_add(c,
                ggml_mul_mat(c, ggml_reshape_2d(c, need("enc_p.mrte.cross_attention.conv_v.weight"), 512, 512), tpre),
                need("enc_p.mrte.cross_attention.conv_v.bias"));                   // [512, NT]
        for (int h = 0; h < 4; h++) {
            const size_t off = (size_t) h * 128 * 4;
            ggml_tensor * qh = ggml_cont(c, ggml_view_2d(c, qall, 128, T, (size_t) 512 * 4, off));
            ggml_tensor * kh = ggml_cont(c, ggml_view_2d(c, kall, 128, NT, (size_t) 512 * 4, off));
            ggml_tensor * vh = ggml_cont(c, ggml_view_2d(c, vall, 128, NT, (size_t) 512 * 4, off));
            ggml_tensor * sc = ggml_scale(c, ggml_mul_mat(c, kh, qh), 1.0f / std::sqrt((float) 128));
            ggml_tensor * p = ggml_soft_max(c, sc);
            ggml_tensor * vhT = ggml_cont(c, ggml_permute(c, vh, 1, 0, 2, 3));   // [NT, 128]
            ggml_tensor * oh = ggml_mul_mat(c, vhT, p);   // out[128, T]: sum_ki vh[d, ki] p[ki, tq]
            attn = attn ? ggml_concat(c, attn, oh, 0) : oh;
        }
        ggml_tensor * o = ggml_add(c,
                ggml_mul_mat(c, ggml_reshape_2d(c, need("enc_p.mrte.cross_attention.conv_o.weight"), 512, 512), attn),
                need("enc_p.mrte.cross_attention.conv_o.bias"));
        o = ggml_add(c, ggml_add(c, o, cpre), ge);                                  // + ssl_enc + ge
        return ggml_add(c,
                ggml_mul_mat(c, ggml_reshape_2d(c, need("enc_p.mrte.c_post.weight"), 512, 192), o),
                need("enc_p.mrte.c_post.bias"));                                    // [192, T]
    }

    void build_graph(int Ty, int NText) {
        ggml_init_params ip = { ggml_tensor_overhead() * 4096, NULL, true };
        gctx = ggml_init(ip);
        ggml_context * c = gctx;
        T = Ty; NT = NText;

        t_y = ggml_new_tensor_2d(c, GGML_TYPE_F32, 768, T);
        ggml_set_input(t_y);
        t_text = ggml_new_tensor_1d(c, GGML_TYPE_I32, NT);
        ggml_set_input(t_text);
        t_ge = ggml_new_tensor_1d(c, GGML_TYPE_F32, 512);
        ggml_set_input(t_ge);

        // ssl_proj (1x1 conv): 权重 gguf ne=(768, 192, 1) → mul_mat 需 [in=768, out=192]:
        // reader shape [1, 768, 192] → ggml ne 反转 = [192, 768, 1]: reshape_2d(192, 768)? 
        // viewer: ne=[1,768,192] → ne0=1 ✗. reshape_2d(t, 768, 192): 数据 flat[c_in?..]
        // torch [out=192, in=768] 行主 → ggml ne=[in=768, out=192] 列主 = flat[o*768 + i] ✓
        ggml_tensor * sslw = need("enc_p.ssl_proj.weight");   // ne=[1, 768, 192]
        ggml_tensor * sslw2 = ggml_reshape_2d(c, sslw, 768, 192);
        ggml_tensor * y = ggml_add(c, ggml_mul_mat(c, sslw2, t_y), need("enc_p.ssl_proj.bias"));
        if (getenv("GSV_ENCP_DEBUG")) { ggml_set_output(y); ggml_set_name(y, "dbg_y0"); }

        y = encoder(c, y, T, "enc_p.encoder_ssl", N_SSL);
        if (getenv("GSV_ENCP_DEBUG")) { ggml_set_output(y); ggml_set_name(y, "dbg_stage_ssl"); }

        // text embedding: get_rows → [192, NT]
        ggml_tensor * temb = ggml_get_rows(c, need("enc_p.text_embedding.weight"), t_text);   // [192, NT]
        if (getenv("GSV_ENCP_DEBUG")) { ggml_set_output(temb); ggml_set_name(temb, "dbg_stage_temb"); }
        ggml_tensor * text_enc = encoder(c, temb, NT, "enc_p.encoder_text", N_TXT);
        if (getenv("GSV_ENCP_DEBUG")) { ggml_set_output(text_enc); ggml_set_name(text_enc, "dbg_stage_text"); }

        // MRTE
        ggml_tensor * ym = mrte(c, y, text_enc, t_ge, T, NT);
        if (getenv("GSV_ENCP_DEBUG")) { ggml_set_output(ym); ggml_set_name(ym, "dbg_stage_mrte"); }

        // encoder2
        ym = encoder(c, ym, T, "enc_p.encoder2", N_E2);
        if (getenv("GSV_ENCP_DEBUG")) { ggml_set_output(ym); ggml_set_name(ym, "dbg_stage_enc2"); }

        // proj (1x1 conv 192→384): 权重 ne=[1, 192, 384] → reshape [192, 384]
        ggml_tensor * projw = need("enc_p.proj.weight");
        ggml_tensor * projw2 = ggml_reshape_2d(c, projw, 192, 384);
        ggml_tensor * stats = ggml_add(c, ggml_mul_mat(c, projw2, ym), need("enc_p.proj.bias"));   // [384, T]
        if (getenv("GSV_ENCP_DEBUG")) { ggml_set_output(stats); ggml_set_name(stats, "dbg_stage_stats"); }
        // y (proj 前) 条件链里喂 bridge
        t_ym = ym;
        ggml_set_output(t_ym);
        ggml_set_name(t_ym, "encp_y");
        // split: m = stats[:192], logs = stats[192:]
        // cont: view 是非连续的 (nb1=384*4), 取回时必须稠密
        t_m = ggml_cont(c, ggml_view_2d(c, stats, 192, T, stats->nb[1], 0));
        t_logs = ggml_cont(c, ggml_view_2d(c, stats, 192, T, stats->nb[1], (size_t) 192 * 4));
        ggml_set_output(t_m);
        ggml_set_output(t_logs);

        g = ggml_new_graph_custom(c, 8192, false);
        ggml_build_forward_expand(g, t_m);
        ggml_build_forward_expand(g, t_logs);
        if (!galloc) galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(s_back));
        if (!ggml_gallocr_alloc_graph(galloc, g)) {
            fprintf(stderr, "[gsv_encp] galloc alloc_graph failed (T=%d NT=%d)\n", T, NT);
            release_graph();
        }
    }
};

gsv_encp::gsv_encp() : p(new impl) {}
gsv_encp::~gsv_encp() {
    impl & s = *p;
    s.release_graph();
    if (s.backend) ggml_backend_free(s.backend);
    if (s.wbuf) ggml_backend_buffer_free(s.wbuf);
    if (s.gf) gguf_free(s.gf);
    if (s.wctx) ggml_free(s.wctx);
    delete p;
}



gsv_encp * gsv_encp::load(const std::string & gguf_path, const gsv_encp_cfg & cfg) {
    gsv_encp * m = new gsv_encp();
    impl & s = *m->p;
    s.n_threads = cfg.n_threads;
    s.verbose = cfg.verbose;
    s.low_ram = cfg.low_ram;

    ggml_backend_dev_t dev = nullptr;
    {
        int gpu_idx = 0; bool gpu_explicit = false;
        const bool want_gpu = gsv_device_parse(cfg.device, &gpu_idx, &gpu_explicit);
        const int n_dev = (int) ggml_backend_dev_count();
        int gpu_seen = 0;
        for (int i = 0; i < n_dev && !dev; i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const auto ty = ggml_backend_dev_type(d);
            if (want_gpu) {
                if ((ty == GGML_BACKEND_DEVICE_TYPE_GPU || ty == GGML_BACKEND_DEVICE_TYPE_IGPU) &&
                    gpu_seen++ == gpu_idx) dev = d;
            } else if (ty == GGML_BACKEND_DEVICE_TYPE_CPU) dev = d;
        }
        if (!dev)
            for (int i = 0; i < n_dev && !dev; i++) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) dev = d;
            }
                if (want_gpu && gpu_explicit && (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU)) {
            fprintf(stderr, "[device] GPU %d not found (run --list-devices)\n", gpu_idx);
            delete m; return nullptr;
        }
if (!dev) { fprintf(stderr, "[gsv_encp] no usable backend device\n"); delete m; return nullptr; }
        if (cfg.verbose) printf("[gsv_encp] device: %s\n", ggml_backend_dev_name(dev));
    }
    s.backend = ggml_backend_dev_init(dev, nullptr);
    if (!s.backend) { fprintf(stderr, "[gsv_encp] backend init failed\n"); delete m; return nullptr; }
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && cfg.n_threads > 0)
        ggml_backend_cpu_set_n_threads(s.backend, cfg.n_threads);
    s.s_back = s.backend;
#if GSV_ENCP_FAST_X86
    {
        const char * fast_env = getenv("GSV_FAST_ENCP");
        const bool want_fast = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU &&
                               fast_env && strcmp(fast_env, "1") == 0;
        if (want_fast) {
            __builtin_cpu_init();
            s.fast_cpu = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
                         __builtin_cpu_supports("avx512f") &&
                         __builtin_cpu_supports("avx512dq") &&
                         __builtin_cpu_supports("avx512bw") &&
                         __builtin_cpu_supports("avx512vl");
            if (!s.fast_cpu)
                fprintf(stderr, "[gsv_encp] GSV_FAST_ENCP=1 ignored: CPU lacks AVX512F/DQ/BW/VL\n");
        }
        if (cfg.verbose) printf("[gsv_encp] fast encp: %s\n", s.fast_cpu ? "on" : "off");
    }
#endif

    gguf_init_params gip = { /*no_alloc*/ true, &s.wctx };
    s.gf = gguf_init_from_file(gguf_path.c_str(), gip);
    if (!s.gf) { fprintf(stderr, "[gsv_encp] failed to open %s\n", gguf_path.c_str()); delete m; return nullptr; }
    // 条件段 GGUF 里还有 ref_enc/wns1/rvq/bridge, 这里只保留 enc_p.* (省显存)
    ggml_context * slice = nullptr;
    s.wbuf = gsv_alloc_prefix_tensors(s.wctx, s.backend, { "enc_p." }, &slice);
    if (s.wbuf) { ggml_free(s.wctx); s.wctx = slice; }
    if (!s.wbuf) { fprintf(stderr, "[gsv_encp] weight buffer alloc failed\n"); delete m; return nullptr; }
    {
        FILE * fp = fopen(gguf_path.c_str(), "rb");
        if (!fp) { fprintf(stderr, "[gsv_encp] reopen failed\n"); delete m; return nullptr; }
        const size_t data_off = gguf_get_data_offset(s.gf);
        const int64_t n_tensors = gguf_get_n_tensors(s.gf);
        for (int64_t ti = 0; ti < n_tensors; ti++) {
            const char * tname = gguf_get_tensor_name(s.gf, ti);
            if (strncmp(tname, "enc_p.", 6) != 0) continue;   // 只上传本模块的权重
            ggml_tensor * tt = ggml_get_tensor(s.wctx, tname);
            if (!tt) continue;
            const size_t nbytes = ggml_nbytes(tt);
            std::vector<char> buf(nbytes);
            if (fseek(fp, (long)(data_off + gguf_get_tensor_offset(s.gf, ti)), SEEK_SET) != 0 ||
                fread(buf.data(), 1, nbytes, fp) != nbytes) {
                fprintf(stderr, "[gsv_encp] read tensor %s failed\n", tname);
                fclose(fp); delete m; return nullptr;
            }
            ggml_backend_tensor_set(tt, buf.data(), 0, nbytes);
        }
        fclose(fp);
    }
    if (cfg.verbose) printf("[gsv_encp] loaded %s\n", gguf_path.c_str());
    return m;
}

bool gsv_encp::encode(const float * y, int T, const int32_t * text, int n_text,
                      const float * ge, std::vector<float> & out_m, std::vector<float> & out_logs,
                      std::vector<float> * out_y, float speed) {
    impl & s = *p;
    if (T <= 0 || n_text <= 0) { fprintf(stderr, "[gsv_encp] bad T/NT\n"); return false; }
    if (T != s.T || n_text != s.NT) {
        s.release_graph();
        s.build_graph(T, n_text);
        if (!s.g) { fprintf(stderr, "[gsv_encp] build_graph failed\n"); return false; }
        if (s.verbose) printf("[gsv_encp] graph rebuilt for T=%d NT=%d\n", T, n_text);
    }
    // y 外部按 torch [C,T] 行主 (flat[c*T + t]) 传入; ggml t_y ne=[768,T] 行主要求
    // flat[i0 + i1*768] = y[t*768 + c] — 需要 [T,C] 行主, 这里转置后写入.
    {
        std::vector<float> yt((size_t) 768 * T);
        for (int t = 0; t < T; t++)
            for (int c = 0; c < 768; c++)
                yt[(size_t) t * 768 + c] = y[(size_t) c * T + t];
        ggml_backend_tensor_set(s.t_y, yt.data(), 0, (size_t) 768 * T * 4);
    }
    ggml_backend_tensor_set(s.t_text, text, 0, (size_t) n_text * 4);
    ggml_backend_tensor_set(s.t_ge, ge, 0, (size_t) 512 * 4);
    // rel-pos 用的零常量张量 (pad) — galloc 分配后内容不保证, 每次清零
    {
        std::vector<float> zbuf;
        for (ggml_tensor * z = ggml_get_first_tensor(s.gctx); z; z = ggml_get_next_tensor(s.gctx, z)) {
            if (strncmp(z->name, "zero_", 5) != 0 || !z->buffer) continue;
            zbuf.assign(ggml_nelements(z), 0.0f);
            ggml_backend_tensor_set(z, zbuf.data(), 0, zbuf.size() * 4);
        }
    }
    if (ggml_backend_graph_compute(s.backend, s.g) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "[gsv_encp] graph compute failed\n");
        s.release_graph();
        return false;
    }
    if (getenv("GSV_ENCP_DEBUG")) {
        // 阶段转储 (对拍用): ggml [C,T] flat[c + t*C] → numpy reshape(T,C).T
        const char * dbg_names[] = { "dbg_y0", "dbg_stage_ssl", "dbg_stage_temb", "dbg_stage_text",
                                     "dbg_stage_mrte", "dbg_stage_enc2", "dbg_stage_stats",
                                     "dbg_ssl_attn0", "dbg_ssl_attn1", "dbg_ssl_attn2" };
        for (const char * nm : dbg_names) {
            ggml_tensor * t = ggml_get_tensor(s.gctx, nm);
            if (!t) continue;
            std::vector<float> buf(ggml_nelements(t));
            ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * 4);
            std::string fn = std::string("tests/golden/_mine_") + nm + ".bin";
            FILE * fp = fopen(fn.c_str(), "wb");
            if (fp) { fwrite(buf.data(), 4, buf.size(), fp); fclose(fp); }
        }
    }
    out_m.assign((size_t) 192 * T, 0.0f);
    out_logs.assign((size_t) 192 * T, 0.0f);
    // ggml 输出 ne=[192,T] 行主 flat[c + t*192] = torch [T,192]; 转置回 torch [C,T] (c*T + t)
    {
        std::vector<float> tmp((size_t) 192 * T);
        ggml_backend_tensor_get(s.t_m, tmp.data(), 0, tmp.size() * 4);
        for (int t = 0; t < T; t++)
            for (int c = 0; c < 192; c++)
                out_m[(size_t) c * T + t] = tmp[(size_t) t * 192 + c];
        ggml_backend_tensor_get(s.t_logs, tmp.data(), 0, tmp.size() * 4);
        for (int t = 0; t < T; t++)
            for (int c = 0; c < 192; c++)
                out_logs[(size_t) c * T + t] = tmp[(size_t) t * 192 + c];
        if (out_y) {
            out_y->assign((size_t) 192 * T, 0.0f);
            ggml_backend_tensor_get(s.t_ym, tmp.data(), 0, tmp.size() * 4);
            for (int t = 0; t < T; t++)
                for (int c = 0; c < 192; c++)
                    (*out_y)[(size_t) c * T + t] = tmp[(size_t) t * 192 + c];
        }
    }
    if (s.low_ram) s.release_graph();
    // speed != 1: repo 在 Encoder.forward 末尾对 hidden 做 F.interpolate(mode="linear") 再 proj。
    // proj 是逐帧线性的，所以直接对 m/logs/y 做同样的时间插值即可（权重和为 1，bias 不变）。
    if (speed > 0.0f && std::fabs(speed - 1.0f) > 1e-6f) {
        const int Tn = (int) ((float) T / speed) + 1;
        if (Tn > 0 && Tn != T) {
            auto interp = [&](std::vector<float> & v) {
                std::vector<float> outv((size_t) 192 * Tn);
                const double scale = (double) T / (double) Tn;
                for (int t = 0; t < Tn; t++) {
                    double src = (t + 0.5) * scale - 0.5;          // align_corners=False
                    if (src < 0) src = 0;
                    if (src > T - 1) src = T - 1;
                    const int i0 = (int) std::floor(src);
                    const int i1 = std::min(i0 + 1, T - 1);
                    const float w = (float) (src - i0);
                    for (int c = 0; c < 192; c++)
                        outv[(size_t) c * Tn + t] =
                            (1.0f - w) * v[(size_t) c * T + i0] + w * v[(size_t) c * T + i1];
                }
                v.swap(outv);
            };
            interp(out_m);
            interp(out_logs);
            if (out_y) interp(*out_y);
        }
    }
    return true;
}
