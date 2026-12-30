#pragma once
#include "gsv_ar_alignment.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__GNUC__) && defined(__x86_64__) && defined(__AVX2__)
#include <immintrin.h>
#define GSV_AR_AVX __attribute__((target("f16c,avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")))
namespace gsv_cpu {
static bool supported() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("f16c") && __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vnni");
}

// One 32-element Q8_0 block from each of 32 consecutive output rows.
// Reorder the resident CPU copy only. The GGUF and its quantization stay intact.
struct ar_block {
    uint32_t qs[8][32];
    uint16_t scale[32];
};
static_assert(sizeof(ar_block) == 32*34, "Q8_0 block layout");
struct ar_input {
    uint32_t qs[8];
    float scale;
    int32_t offset;
};
static bool can_pack(const ggml_tensor * w) {
    return w->type == GGML_TYPE_Q8_0 && w->ne[0] % 32 == 0 && w->ne[0] <= 2048 &&
           w->ne[1] % 32 == 0 && ggml_is_matrix(w) && ggml_is_contiguous(w);
}
static void pack(ggml_tensor * w) {
    const int nb = w->ne[0]/32;
    std::vector<ar_block> buf(nb);
    for (int i = 0; i < w->ne[1]; i += 32) {
        uint8_t * base = (uint8_t *)w->data + i*w->nb[1];
        for (int j = 0; j < 32; ++j) {
            for (int l = 0; l < nb; ++l) {
                const uint8_t * p = base + j*w->nb[1] + 34*l;
                memcpy(&buf[l].scale[j], p, 2);
                for (int h = 0; h < 8; ++h) {
                    uint32_t q;
                    memcpy(&q, p+2+4*h, 4);
                    buf[l].qs[h][j] = q ^ 0x80808080u;
                }
            }
        }
        memcpy(base, buf.data(), nb*sizeof(ar_block));
    }
}

GSV_AR_AVX static void quantize(const float * x, ar_input * y, int count) {
    for (int l = 0; l < count; ++l, x+=32) {
        __m512 v0 = _mm512_loadu_ps(x);
        __m512 v1 = _mm512_loadu_ps(x+16);
        float mx = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0),_mm512_abs_ps(v1)));
        __m512 inv = _mm512_set1_ps(mx == 0.f ? 0.f : 127.f/mx);
        __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0,inv));
        __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1,inv));
        _mm_storeu_si128((__m128i *)(y[l].qs  ), _mm512_cvtepi32_epi8(i0));
        _mm_storeu_si128((__m128i *)(y[l].qs+4), _mm512_cvtepi32_epi8(i1));
        y[l].scale = _cvtsh_ss(_cvtss_sh(mx/127.f,_MM_FROUND_TO_NEAREST_INT));
        y[l].offset = -128 * _mm512_reduce_add_epi32(_mm512_add_epi32(i0,i1));
    }
}

template<int N>
GSV_AR_AVX __attribute__((noinline)) static void linear_tile(
        const ar_block * a, const ar_input * x, float * dst, int m, int nb) {
    const ar_input * y[N];
    for (int t = 0; t < N; ++t) y[t] = x + t*nb;
    __m512 acc[N][2] = {};
    for (int l = 0; l < nb; ++l) {
        __m512i q[N][2];
        #pragma GCC unroll 8
        for (int t = 0; t < N; ++t) {
            q[t][0] = q[t][1] = _mm512_set1_epi32(y[t][l].offset);
        }
        #pragma GCC unroll 8
        for (int h = 0; h < 8; ++h) {
            const __m512i w0 = _mm512_loadu_si512(a[l].qs[h]);
            const __m512i w1 = _mm512_loadu_si512(a[l].qs[h]+16);
            #pragma GCC unroll 8
            for (int t = 0; t < N; ++t) {
                __m512i b = _mm512_set1_epi32(y[t][l].qs[h]);
                q[t][0] = _mm512_dpbusd_epi32(q[t][0],w0,b);
                q[t][1] = _mm512_dpbusd_epi32(q[t][1],w1,b);
            }
        }
        const __m512 d0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)a[l].scale));
        const __m512 d1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(a[l].scale+16)));
        #pragma GCC unroll 8
        for (int t = 0; t < N; ++t) {
            __m512 d = _mm512_set1_ps(y[t][l].scale);
            acc[t][0] = _mm512_fmadd_ps(_mm512_mul_ps(d0,d),_mm512_cvtepi32_ps(q[t][0]),acc[t][0]);
            acc[t][1] = _mm512_fmadd_ps(_mm512_mul_ps(d1,d),_mm512_cvtepi32_ps(q[t][1]),acc[t][1]);
        }
    }
    for (int t = 0; t < N; ++t) {
        _mm512_storeu_ps(dst+t*m,acc[t][0]);
        _mm512_storeu_ps(dst+t*m+16,acc[t][1]);
    }
}

static void linear_op(ggml_tensor * dst, int ith, int nth, void * user) {
    auto * w = dst->src[0];
    auto * x = dst->src[1];
    const int m = w->ne[1], n = ggml_nrows(x), nb = w->ne[0]/32;
    // Prefill partitions tokens. Keep eight input rows in cache and quantize
    // each just once. During single-step decoding, split the output channels.
    const bool prefill = n >= 8*nth;
    const int first = prefill ? n*ith/nth : 0, last = prefill ? n*(ith+1)/nth : n;
    const int lo = prefill ? 0 : m/32 * ith/nth, hi = prefill ? m/32 : m/32 * (ith+1)/nth;
    const ar_block * weight = (const ar_block *)w->data;
    float * out = (float *)dst->data;
    alignas(64) ar_input u[8*64];
    // Text is left-padded. A masked key never contributes to any logit,
    // but initialize its output for subsequent row-wise operations.
    const auto * padding = prefill ? static_cast<const int *>(user) : nullptr;
    for (int t = first; t < last; ) {
        int rows = std::min(last-t,8);
        if (padding) {
            const int s = int(x->ne[1]);
            const int b = t/s;
            const int live = b*s + padding[b];
            if (t < live) {
                const int next = std::min(last,live);
                std::fill(out+(size_t)t*m,out+(size_t)next*m,0.f);
                t = next;
                continue;
            }
            rows = std::min(rows,(b+1)*s-t);
        }
        quantize((const float *)x->data + (size_t)t*nb*32,u,rows*nb);
        for (int i = lo; i < hi; ++i) {
            const ar_block * a = weight + i*nb;
            float * c = out + (size_t)t*m + i*32;
            // One pass over these weights for all active rows, including
            // the partial batch when some sequences have reached EOS.
            switch (rows) {
                case 1: linear_tile<1>(a,u,c,m,nb); break;
                case 2: linear_tile<2>(a,u,c,m,nb); break;
                case 3: linear_tile<3>(a,u,c,m,nb); break;
                case 4: linear_tile<4>(a,u,c,m,nb); break;
                case 5: linear_tile<5>(a,u,c,m,nb); break;
                case 6: linear_tile<6>(a,u,c,m,nb); break;
                case 7: linear_tile<7>(a,u,c,m,nb); break;
                case 8: linear_tile<8>(a,u,c,m,nb); break;
            }
        }
        t += rows;
    }
}

static ggml_tensor * linear(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, int * padding = nullptr) {
    GGML_ASSERT(ggml_is_contiguous(x) && x->type == GGML_TYPE_F32 && x->ne[0] == w->ne[0]);
    ggml_tensor * args[] = {w,x};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,w->ne[1],x->ne[1],x->ne[2],x->ne[3],
                          args,2,linear_op,GGML_N_TASKS_MAX,padding);
}
// Values are scores minus the row maximum. Range reduction keeps the
// polynomial's argument within +/-ln(2)/2. No positive overflow is possible.
GSV_AR_AVX static inline __m512 exp_neg(__m512 x) {
    x = _mm512_max_ps(x,_mm512_set1_ps(-88.f));
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x,_mm512_set1_ps(1.4426950408889634f)),
                                   _MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n,_mm512_set1_ps(0.6931471805599453f),x);
    __m512 p = _mm512_set1_ps(1.f/720.f);
    p = _mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f/120.f));
    p = _mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f/24.f));
    p = _mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f/6.f));
    p = _mm512_fmadd_ps(p,r,_mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f));
    p = _mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f));
    return _mm512_scalef_ps(p,n);
}
GSV_AR_AVX static inline __m512 h16(const uint16_t * p) {
    return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)p));
}

// CPU single-token decode only, with contiguous 32-channel FP16 keys and
// values. The mask in run_decode is a run of -inf followed by zeros.
GSV_AR_AVX static void decode_attention(ggml_tensor * dst, int ith, int nth, void *) {
    auto * q = dst->src[0];
    auto * k = dst->src[1];
    auto * v = dst->src[2];
    auto * mask = dst->src[3];
    int nh = q->ne[2], L = k->ne[1];
    alignas(64) float score[4096];
    for (int b = 0; b < q->ne[3]; ++b) {
        const uint16_t * mp = (const uint16_t *)mask->data + b*L;
        int skip = 0;
        while (skip < L && mp[skip] != 0) ++skip;
        int n = L-skip;
        GGML_ASSERT(n>0 && n<=4096);
        for (int h = ith; h < nh; h+=nth) {
            const float * qp = (const float *)((const char *)q->data + b*q->nb[3]+h*q->nb[2]);
            const uint16_t * kp = (const uint16_t *)((const char *)k->data + b*k->nb[3]+h*k->nb[2]) + skip*32;
            const uint16_t * vp = (const uint16_t *)((const char *)v->data + b*v->nb[3]+h*v->nb[2]) + skip*32;
            __m512 q0 = _mm512_loadu_ps(qp), q1 = _mm512_loadu_ps(qp+16);
            #pragma GCC unroll 4
            for (int l = 0; l < n; ++l) {
                const uint16_t * p = kp + l*32;
                const __m512 dot = _mm512_fmadd_ps(q0,h16(p),_mm512_mul_ps(q1,h16(p+16)));
                score[l] = _mm512_reduce_add_ps(dot)*0.1767766952966369f;
            }
            const int len = (n+15)&~15;
            for (int l=n;l<len;++l) score[l]=-INFINITY;
            __m512 mx = _mm512_set1_ps(-INFINITY);
            for (int l=0;l<len;l+=16) mx=_mm512_max_ps(mx,_mm512_load_ps(score+l));
            mx = _mm512_set1_ps(_mm512_reduce_max_ps(mx));
            __m512 sum = _mm512_setzero_ps();
            for (int l=0;l<len;l+=16) {
                __m512 s = exp_neg(_mm512_sub_ps(_mm512_load_ps(score+l),mx));
                _mm512_store_ps(score+l,s);
                sum = _mm512_add_ps(sum,s);
            }
            __m512 y0 = _mm512_setzero_ps(), y1 = _mm512_setzero_ps();
            for (int l=0;l<n;++l) {
                const __m512 p = _mm512_set1_ps(score[l]);
                y0 = _mm512_fmadd_ps(p,h16(vp+l*32),y0);
                y1 = _mm512_fmadd_ps(p,h16(vp+l*32+16),y1);
            }
            __m512 inv = _mm512_set1_ps(1.f/_mm512_reduce_add_ps(sum));
            float * y = (float *)dst->data + (b*nh+h)*32;
            _mm512_storeu_ps(y,_mm512_mul_ps(y0,inv));
            _mm512_storeu_ps(y+16,_mm512_mul_ps(y1,inv));
        }
    }
}

// In prefill we have many queries for the same head. Transpose the keys once
// and reuse each cache line across eight queries. The left-pad + causal mask
// only needs to be looked up for each block's end and the softmax tail.
GSV_AR_AVX static void prefill_attention(ggml_tensor * dst, int ith, int nth, void * user) {
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    const int S = q->ne[1], nh = q->ne[2], B = q->ne[3];
    const int stride = q->nb[1]/4, P = (S+31)&~31;
    constexpr int M = 8;
    std::vector<float> scratch(P * (64+M));
    float * keys = scratch.data();
    float * val = keys + P*32;
    float * sc = val + P*32;
    const __m512 scale = _mm512_set1_ps(0.1767766952966369f);
    const __m512 neg_inf = _mm512_set1_ps(-INFINITY);
    const __m512i idx = _mm512_mullo_epi32(_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),_mm512_set1_epi32(stride));
    for (int bh=ith;bh<B*nh;bh+=nth) {
        const int b=bh/nh, h=bh%nh;
        const size_t off = b*q->nb[3]+h*q->nb[2];
        const float * qp = (const float *)((const char *)q->data+off);
        const float * kp = (const float *)((const char *)k->data+off);
        const float * vp = (const float *)((const char *)v->data+off);
        const uint16_t * mp = (const uint16_t *)mask->data + b*S*S;
        int skip = 0, prefix = S;
        while (skip<S && mp[skip]!=0) ++skip;
        while (prefix>skip && mp[prefix-1]!=0) --prefix;
        GGML_ASSERT(prefix>skip);
        for (int l=0;l<S;l+=32) {
            for (int i=0;i<32;++i) {
                for (int j=0;j<32;j+=16) {
                    const int valid = std::min(16,std::max(0,S-l-j));
                    __m512 key = _mm512_setzero_ps();
                    if (valid) key=_mm512_mask_i32gather_ps(key,(1u<<valid)-1,idx,kp+(l+j)*stride+i,4);
                    _mm512_storeu_ps(keys+l*32+i*32+j,key);
                }
            }
        }
        for (int l=skip;l<S;++l) {
            _mm512_storeu_ps(val+l*32, _mm512_loadu_ps(vp+l*stride));
            _mm512_storeu_ps(val+l*32+16, _mm512_loadu_ps(vp+l*stride+16));
        }
        const int begin = user ? skip : 0;
        for (int a=0;a<begin;++a) std::fill_n((float *)dst->data+((b*S+a)*nh+h)*32,32,0.f);
        for (int a=begin;a<S;a+=M) {
            const int live = std::min(M,S-a);
            const int last = std::max(prefix,a+live);
            for (int l=skip&~31;l<last;l+=32) {
                __m512 dot[M][2] = {};
                for (int i=0;i<32;++i) {
                    __m512 k0=_mm512_loadu_ps(keys+l*32+i*32);
                    __m512 k1=_mm512_loadu_ps(keys+l*32+i*32+16);
                    #pragma GCC unroll 8
                    for (int r=0;r<M;++r) {
                        __m512 x=_mm512_set1_ps(qp[(a+(r<live?r:0))*stride+i]);
                        dot[r][0]=_mm512_fmadd_ps(x,k0,dot[r][0]);
                        dot[r][1]=_mm512_fmadd_ps(x,k1,dot[r][1]);
                    }
                }
                #pragma GCC unroll 8
                for (int r=0;r<M;++r) {
                    _mm512_storeu_ps(sc+r*P+l,_mm512_mul_ps(dot[r][0],scale));
                    _mm512_storeu_ps(sc+r*P+l+16,_mm512_mul_ps(dot[r][1],scale));
                }
            }
            float inv[M];
            for (int r=0;r<M;++r) {
                float * row=sc+r*P;
                const int end=std::min(last,std::max(prefix,a+r+1));
                __m512 mx=neg_inf;
                for (int l=skip;l+16<=end;l+=16) mx=_mm512_max_ps(mx,_mm512_loadu_ps(row+l));
                const int tail=skip+((end-skip)&~15);
                if (tail<end) mx=_mm512_max_ps(mx,_mm512_mask_loadu_ps(neg_inf,(1u<<(end-tail))-1,row+tail));
                mx=_mm512_set1_ps(_mm512_reduce_max_ps(mx));
                __m512 sum=_mm512_setzero_ps();
                for (int l=skip;l<end;l+=16) {
                    const __mmask16 m=l+16<=end?0xffff:(1u<<(end-l))-1;
                    __m512 x=_mm512_mask_loadu_ps(neg_inf,m,row+l);
                    x=_mm512_maskz_mov_ps(m,exp_neg(_mm512_sub_ps(x,mx)));
                    sum=_mm512_add_ps(sum,x);
                    _mm512_mask_storeu_ps(row+l,m,x);
                }
                std::fill(row+end,row+last,0.f);
                inv[r]=1.f/_mm512_reduce_add_ps(sum);
            }
            __m512 acc[M][2]={};
            for (int l=skip;l<last;++l) {
                const __m512 v0=_mm512_loadu_ps(val+l*32), v1=_mm512_loadu_ps(val+l*32+16);
                #pragma GCC unroll 8
                for (int r=0;r<M;++r) {
                    __m512 x=_mm512_set1_ps(sc[r*P+l]);
                    acc[r][0]=_mm512_fmadd_ps(x,v0,acc[r][0]);
                    acc[r][1]=_mm512_fmadd_ps(x,v1,acc[r][1]);
                }
            }
            for (int r=0;r<live;++r) {
                float * y=(float *)dst->data+((b*S+a+r)*nh+h)*32;
                _mm512_storeu_ps(y,_mm512_mul_ps(acc[r][0],_mm512_set1_ps(inv[r])));
                _mm512_storeu_ps(y+16,_mm512_mul_ps(acc[r][1],_mm512_set1_ps(inv[r])));
            }
        }
    }
}

// For HD=32 each group of 16 keys is a 16-lane VNNI dot product.
// Keep both scales with the keys. Softmax can read them while the key rows
// are hot instead of touching each value row twice. Each value dword has
// the same feature for four time steps. Total size is still 72 bytes/token.
struct key_group {
    uint32_t keys[8][16];
    float scale[16];
    float value_scale[16];
};
struct value_group {
    uint32_t values[4][32];
};
static_assert(sizeof(key_group)==640 && sizeof(value_group)==512, "cache layout");

GSV_AR_AVX static inline __m256i quant_head(const float * src, float & scale) {
    const __m512 a = _mm512_loadu_ps(src), b = _mm512_loadu_ps(src+16);
    const float mx = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a),_mm512_abs_ps(b)));
    scale = mx / 127.f;
    const __m512 s = _mm512_set1_ps(mx>0 ? 127.f/mx : 0.f);
    __m128i x = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(a,s)));
    __m128i y = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(b,s)));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(x),y,1);
}

GSV_AR_AVX static inline void store_head(key_group * keys, value_group * vals, int pos,
                                         const float * k, const float * v) {
    const int g = pos/16, r = pos%16;
    key_group & kg = keys[g];
    value_group & vg = vals[g];
    if (r==0) {
        memset(&kg,0,sizeof(kg));
        memset(&vg,0,sizeof(vg));
    }
    const __m256i x = quant_head(k, kg.scale[r]);
    const __m256i y = quant_head(v, kg.value_scale[r]);
    alignas(32) uint32_t tmp[8];
    _mm256_store_si256((__m256i *)tmp, _mm256_xor_si256(x,_mm256_set1_epi8(-128)));
    #pragma GCC unroll 8
    for (int i=0;i<8;++i) kg.keys[i][r] = tmp[i];
    auto * row=vg.values[r/4];
    const __mmask64 mask=0x1111111111111111ULL<<(r%4);
    const auto shift=_mm_cvtsi32_si128((r%4)*8);
    auto lo=_mm512_cvtepu8_epi32(_mm256_castsi256_si128(y));
    auto hi=_mm512_cvtepu8_epi32(_mm256_extracti128_si256(y,1));
    _mm512_mask_storeu_epi8(row,mask,_mm512_sll_epi32(lo,shift));
    _mm512_mask_storeu_epi8(row+16,mask,_mm512_sll_epi32(hi,shift));
}

GSV_AR_AVX static void prefill_kv(ggml_tensor * dst, int ith, int nth, void *) {
    auto * k=dst->src[0], * v=dst->src[1], * kc=dst->src[2], * vc=dst->src[3];
    const int nh = k->ne[2], S = k->ne[1];
    GGML_ASSERT(kc->ne[0]==10 && vc->ne[0]==8 && kc->ne[1]>=S && vc->ne[1]>=S);
    for (int bh=ith;bh<nh*k->ne[3];bh+=nth) {
        size_t offset=(bh/nh)*k->nb[3]+(bh%nh)*k->nb[2];
        auto * keys=(key_group *)((char *)kc->data+bh*kc->nb[2]);
        auto * vals=(value_group *)((char *)vc->data+bh*vc->nb[2]);
        for (int l=0;l<S;l++,offset+=k->nb[1]) {
            store_head(keys,vals,l,(const float *)((char *)k->data+offset),
                                     (const float *)((char *)v->data+offset));
        }
    }
    if (ith==0) *(float *)dst->data=0.f;
}

#if ((defined(__clang__) && __clang_major__ >= 15) || (!defined(__clang__) && __GNUC__ >= 11))
#define GSV_AR_FAST_KV 1
#define GSV_AR_BF16 __attribute__((target("f16c,avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512bf16")))
static bool prefill_bf16_available() {
    return supported() && __builtin_cpu_supports("avx512bf16");
}

// Each dword holds two consecutive values of a single output channel.
GSV_AR_BF16 static inline __m512i pair_values(__m512 a, __m512 b) {
    const auto perm=_mm512_setr_epi32(
        0x00100000,0x00110001,0x00120002,0x00130003,0x00140004,0x00150005,0x00160006,0x00170007,
        0x00180008,0x00190009,0x001a000a,0x001b000b,0x001c000c,0x001d000d,0x001e000e,0x001f000f);
    return _mm512_permutexvar_epi16(perm,(__m512i)_mm512_cvtne2ps_pbh(b,a));
}

// The text prefix is bidirectional. The prompt is causal. Writing each head
// to its final cache slot first lets all queries share its quantized keys.
GSV_AR_BF16 static void prefill_q8(ggml_tensor * dst,int ith,int nth,void * user) {
    const auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2], * mask=dst->src[3];
    auto * kc=dst->src[4], * vc=dst->src[5];
    const int S=q->ne[1], H=q->ne[2], B=q->ne[3], stride=q->nb[1]/4, L=(S+15)&~15;
    GGML_ASSERT(q->ne[0]==32 && S<=4096 && kc->ne[0]==10 && vc->ne[0]==8 && kc->ne[1]>=L && vc->ne[1]>=L);
    constexpr int M=8;
    std::vector<float> logits(L*M);
    // Pack pairs of values by channel for dpbf16. Reuse the scratch across heads.
    std::vector<uint32_t> storage(L*16+M*L/2);
    auto * values=storage.data();
    auto * weights=values+16*L;
    for(int bh=ith;bh<B*H;bh+=nth) {
        const int b=bh/H,h=bh%H;
        const size_t off=b*q->nb[3]+h*q->nb[2];
        auto * qp=(const float *)((const char *)q->data+off);
        auto * kp=(const float *)((const char *)k->data+off);
        auto * vp=(const float *)((const char *)v->data+off);
        auto * mp=(const uint16_t *)mask->data+(size_t)b*S*S;
        int skip=0,prefix=S;
        while(skip<S && mp[skip]!=0)++skip;
        while(prefix>skip && mp[prefix-1]!=0)--prefix;
        GGML_ASSERT(prefix>skip);
        const int start=skip/16;
        auto * keys=(key_group *)((char *)kc->data+bh*kc->nb[2]);
        auto * vals=(value_group *)((char *)vc->data+bh*vc->nb[2]);
        for(int l=0;l<S;++l)store_head(keys,vals,l,kp+l*stride,vp+l*stride);
        for(int l=0;l<S;l+=2) {
            const auto * p=vp+l*stride;
            for(int j=0;j<2;++j) {
                auto y=l+1<S?_mm512_loadu_ps(p+stride+j*16):_mm512_setzero_ps();
                _mm512_storeu_si512(values+l*16+j*16,pair_values(_mm512_loadu_ps(p+j*16),y));
            }
        }
        const int begin = user ? skip : 0;
        for (int a=0;a<begin;++a) std::fill_n((float *)dst->data+((b*S+a)*H+h)*32,32,0.f);
        for (int a=begin;a<S;a+=M) {
            const int n=std::min(S-a,M),last=std::max(prefix,a+n),end=(last+15)/16;
            ar_input qi[M];
            __m512 mx[M],scale[M],inv[M];
            for(int r=0;r<M;++r) {
                quantize(qp+(a+std::min(r,n-1))*stride,qi+r,1);
                scale[r]=_mm512_set1_ps(qi[r].scale*.1767766952966369f);
                mx[r]=_mm512_set1_ps(-INFINITY);
            }
            for(int g=start;g<end;++g) {
                __m512i dot[M];
                for(int r=0;r<M;++r)dot[r]=_mm512_set1_epi32(qi[r].offset);
                #pragma GCC unroll 8
                for(int i=0;i<8;++i) {
                    auto key=_mm512_loadu_si512(keys[g].keys[i]);
                    #pragma GCC unroll 8
                    for(int r=0;r<M;++r)dot[r]=_mm512_dpbusd_epi32(dot[r],key,_mm512_set1_epi32(qi[r].qs[i]));
                }
                auto ks=_mm512_loadu_ps(keys[g].scale);
                const auto ind=_mm512_add_epi32(_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),_mm512_set1_epi32(g*16));
                #pragma GCC unroll 8
                for(int r=0;r<M;++r) {
                    const int stop=std::max(prefix,a+std::min(r,n-1)+1);
                    const __mmask16 m=_mm512_cmpge_epi32_mask(ind,_mm512_set1_epi32(skip)) &
                                      _mm512_cmplt_epi32_mask(ind,_mm512_set1_epi32(stop));
                    auto z=_mm512_mul_ps(_mm512_cvtepi32_ps(dot[r]),ks);
                    auto f=_mm512_mask_mul_ps(_mm512_set1_ps(-INFINITY),m,z,scale[r]);
                    mx[r]=_mm512_max_ps(mx[r],f);
                    _mm512_storeu_ps(logits.data()+L*r+16*g,f);
                }
            }
            for(int r=0;r<M;++r) {
                const auto top=_mm512_set1_ps(_mm512_reduce_max_ps(mx[r]));
                auto sum=_mm512_setzero_ps();
                for(int g=start;g<end;++g) {
                    auto z=exp_neg(_mm512_sub_ps(_mm512_loadu_ps(logits.data()+L*r+16*g),top));
                    sum=_mm512_add_ps(sum,z);
                    _mm256_storeu_si256((__m256i *)(weights+L/2*r+8*g),(__m256i)_mm512_cvtneps_pbh(z));
                }
                inv[r]=_mm512_set1_ps(1.f/_mm512_reduce_add_ps(sum));
            }
            __m512 acc[M][2]={};
            for(int l=skip/2;l<(last+1)/2;++l) {
                auto v0=(__m512bh)_mm512_loadu_si512(values+l*32);
                auto v1=(__m512bh)_mm512_loadu_si512(values+l*32+16);
                #pragma GCC unroll 8
                for(int r=0;r<M;++r) {
                    auto p=(__m512bh)_mm512_set1_epi32(weights[r*(L/2)+l]);
                    acc[r][0]=_mm512_dpbf16_ps(acc[r][0],v0,p);
                    acc[r][1]=_mm512_dpbf16_ps(acc[r][1],v1,p);
                }
            }
            for(int r=0;r<n;++r) {
                float * out=(float *)dst->data+((b*S+a+r)*H+h)*32;
                for(int i=0;i<2;++i)_mm512_storeu_ps(out+16*i,_mm512_mul_ps(acc[r][i],inv[r]));
            }
        }
    }
}
#undef GSV_AR_BF16
#endif

struct decode_rows {
    const int * rows;
    gsv_ar_alignment::sample * peaks;
    int layer, text_end, prompt_phones;

    // Moving text-attention heads shared by the v2 base and its fine-tunes.
    // Head numbers and layer numbers are zero-based.
    int probe(int h) const {
        if (layer == 3 && h == 7) return 0;
        if (layer == 4) return h == 7 ? 1 : h == 11 ? 2 : h == 14 ? 3 : -1;
        if (layer == 5) return h == 7 ? 4 : h == 10 ? 5 : -1;
        return -1;
    }
};

GSV_AR_AVX static void decode_q8(ggml_tensor * dst, int ith, int nth, void * user) {
    const auto * batch = static_cast<const decode_rows *>(user);
    const auto * rows = batch ? batch->rows : nullptr;
    auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2];
    auto * kc=dst->src[3], * vc=dst->src[4], * mask=dst->src[5];
    const int L = mask->ne[0], nh = q->ne[2];
    alignas(64) float score[4096];
    GGML_ASSERT(L<=4096 && L<=kc->ne[1] && L<=vc->ne[1] && kc->ne[0]==10 && vc->ne[0]==8);
    for (int b=0;b<q->ne[3];++b) {
        auto * mp=(const uint16_t *)mask->data+b*L;
        int skip=0;
        while (skip<L && mp[skip]!=0) ++skip;
        GGML_ASSERT(skip<L);
        const int start=skip/16, end=(L+15)/16;
        for (int h=ith;h<nh;h+=nth) {
            const int bh=b*nh+h;
            const size_t off=b*q->nb[3]+h*q->nb[2];
            const int slot=(rows ? rows[b] : b)*nh+h;
            auto * keys=(key_group *)((char *)kc->data+slot*kc->nb[2]);
            auto * vals=(value_group *)((char *)vc->data+slot*vc->nb[2]);
            store_head(keys,vals,L-1,(const float *)((char *)k->data+off),
                                      (const float *)((char *)v->data+off));
            if (h+nth<nh) {
                const auto * next_k=(const char *)keys+nth*kc->nb[2]+start*sizeof(key_group);
                const auto * next_v=(const char *)vals+nth*vc->nb[2]+start*sizeof(value_group);
                for (int i=0;i<6;++i) {
                    _mm_prefetch(next_k+i*64,_MM_HINT_T1);
                    _mm_prefetch(next_v+i*64,_MM_HINT_T1);
                }
            }
            ar_input qi;
            quantize((const float *)((char *)q->data+off),&qi,1);
            const __m512 s=_mm512_set1_ps(qi.scale*0.1767766952966369f);
            const __m512i offset=_mm512_set1_epi32(qi.offset);
            __m512 mx=_mm512_set1_ps(-INFINITY);
            #pragma GCC unroll 4
            for (int g=start;g<end;++g) {
                const auto * panel=(const char *)&vals[g];
                for (int i=0;i<8;i+=2) _mm_prefetch(panel+i*64,_MM_HINT_T1);
                // Two independent VNNI chains shorten the dependency path.
                __m512i partial[2]={offset,_mm512_setzero_si512()};
                #pragma GCC unroll 8
                for (int i=0;i<8;++i) {
                    const __m512i w=_mm512_loadu_si512(keys[g].keys[i]);
                    partial[i&1]=_mm512_dpbusd_epi32(partial[i&1],w,_mm512_set1_epi32(qi.qs[i]));
                }
                const auto y=_mm512_add_epi32(partial[0],partial[1]);
                __m512 dot=_mm512_mul_ps(_mm512_cvtepi32_ps(y),_mm512_mul_ps(s,_mm512_loadu_ps(keys[g].scale)));
                const __mmask16 m=(g==start?0xffffu<<(skip&15):0xffffu) &
                                  (g==end-1?0xffffu>>((16-L)&15):0xffffu);
                dot=_mm512_mask_mov_ps(_mm512_set1_ps(-INFINITY),m,dot);
                _mm512_store_ps(score+16*g,dot);
                mx=_mm512_max_ps(mx,dot);
            }
            mx=_mm512_set1_ps(_mm512_reduce_max_ps(mx));
            const int probe = batch && batch->peaks ? batch->probe(h) : -1;
            int pos = -1;
            float peak = 0.f;
            if (probe >= 0) {
                int index = int(std::max_element(score+skip,score+batch->text_end)-score);
                pos = index - skip - batch->prompt_phones;
                peak = std::exp(score[index] - _mm512_cvtss_f32(mx));
            }
            __m512 sum=_mm512_setzero_ps();
            __m512 top=_mm512_setzero_ps();
            #pragma GCC unroll 4
            for (int g=start;g<end;++g) {
                __m512 p=exp_neg(_mm512_sub_ps(_mm512_load_ps(score+16*g),mx));
                sum=_mm512_add_ps(sum,p);
                __m512 w=_mm512_mul_ps(p,_mm512_loadu_ps(keys[g].value_scale));
                _mm512_store_ps(score+16*g,w);
                top=_mm512_max_ps(top,w);
            }
            if (probe >= 0) {
                batch->peaks[rows ? rows[b] : b][probe] = peak >= 0.05f * _mm512_reduce_add_ps(sum) ? pos : -1;
            }
            // Share one positive coefficient scale across the head. Split
            // 16-bit coefficients into two VNNI products with I32 accumulation.
            const float scale=_mm512_reduce_max_ps(top)/65535.f;
            const auto mul=_mm512_set1_ps(scale>0.f?1.f/scale:0.f);
            __m512i ah[2][2]={},al[2][2]={};
            for(int g=start;g<end;++g) {
                // While consuming this head's values, bring the next owned
                // head's key and value groups into L2. Both share the mask.
                if (h+nth < nh) {
                    auto * nk = (const char *)&keys[g] + nth*kc->nb[2];
                    auto * nv = (const char *)&vals[g] + nth*vc->nb[2];
                    for (int i=0;i<10;++i) _mm_prefetch(nk+i*64,_MM_HINT_T1);
                    for (int i=0;i<8;++i) _mm_prefetch(nv+i*64,_MM_HINT_T1);
                }
                __m512i coeff=_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(score+16*g),mul));
                const __m128i lo=_mm512_cvtepi32_epi8(coeff);
                const __m128i hi=_mm512_cvtepi32_epi8(_mm512_srli_epi32(coeff,8));
                alignas(16) uint32_t wl[4],wh[4];
                _mm_store_si128((__m128i*)wl,lo);
                _mm_store_si128((__m128i*)wh,hi);
                #pragma GCC unroll 4
                for(int j=0;j<4;++j) {
                    __m512i low=_mm512_set1_epi32(wl[j]), high=_mm512_set1_epi32(wh[j]);
                    #pragma GCC unroll 2
                    for(int t=0;t<2;++t) {
                        auto v=_mm512_loadu_si512(vals[g].values[j]+t*16);
                        ah[t][j&1]=_mm512_dpbusd_epi32(ah[t][j&1],high,v);
                        al[t][j&1]=_mm512_dpbusd_epi32(al[t][j&1],low,v);
                    }
                }
            }
            const __m512 inv=_mm512_set1_ps(scale/_mm512_reduce_add_ps(sum));
            float * out=(float *)dst->data + 32*bh;
            for(int t=0;t<2;++t) {
                __m512 low=_mm512_cvtepi32_ps(_mm512_add_epi32(al[t][0],al[t][1]));
                __m512 high=_mm512_cvtepi32_ps(_mm512_add_epi32(ah[t][0],ah[t][1]));
                _mm512_storeu_ps(out+t*16,_mm512_mul_ps(_mm512_fmadd_ps(high,_mm512_set1_ps(256.f),low),inv));
            }
        }
    }
}
} // namespace gsv_cpu
#endif
