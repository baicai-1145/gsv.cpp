// End-to-end dispatch, workspace sizing, padding and activation test for patch 0006.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

struct shape {
    int t, ic, oc, k, pad, dil;
    bool residual, bias;
    float scale, before, after;
    int threads = 0;
};

static bool check(ggml_backend_t be, shape s, bool & changed, bool allow_mixed = true,
                  std::vector<float> * output = nullptr, int origin = 0, bool quantized = false) {
    const int n = s.t + 2*s.pad - (s.k-1)*s.dil;
    ggml_context * ctx = ggml_init({8*1024*1024, nullptr, true});
    auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.k, s.ic, s.oc);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.t, s.ic);
    auto * b = s.bias ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, s.oc) : nullptr;
    auto * r = s.residual ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, s.oc) : nullptr;
    auto * y = ggml_conv_direct_1d_fused(ctx, w, x, b, r, s.pad, s.dil, s.after, s.scale, s.before);
#ifdef GGML_CONV_DIRECT_1D_MIXED
    if (allow_mixed) ggml_conv_direct_1d_set_mixed(y);
#endif
#ifdef GGML_CONV_DIRECT_1D_ORIGIN
    ggml_conv_direct_1d_set_origin(y, origin);
#else
    (void) origin;
#endif
    auto * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    auto * alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (y->ne[0] != n || y->ne[1] != s.oc || !ggml_gallocr_alloc_graph(alloc, gf)) return false;
    std::mt19937 gen(428);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    auto fill = [&](ggml_tensor * a, float scale) {
        if (!a) return;
        auto * data = (float *)a->data;
        for (int i = 0; i < ggml_nelements(a); ++i) data[i] = scale*dist(gen);
    };
    fill(w, 1.f/std::sqrt(float(s.ic*s.k)));
    fill(x, 1.f);
    fill(b, .05f);
    fill(r, .1f);
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) return false;
    auto act = [](double z, float slope) { return z >= 0 || !slope ? z : z*slope; };
    double noise = 0, power = 0, worst = 0;
    for (int o = 0; o < s.oc; ++o) {
        for (int t = 0; t < n; ++t) {
            double sum = b ? ((float *)b->data)[o] : 0.;
            for (int c = 0; c < s.ic; ++c) {
                for (int k = 0; k < s.k; ++k) {
                    const int u = t + k*s.dil - s.pad;
                    if (u < 0 || u >= s.t) continue;
                    const float v = ((float *)x->data)[c*s.t+u];
                    sum += act(v*s.scale,s.before) * ((float *)w->data)[(o*s.ic+c)*s.k+k];
                }
            }
            if (r) sum += ((float *)r->data)[o*n+t];
            double ref = act(sum, s.after);
            double diff = ref - ((float *)y->data)[o*n+t];
            power += ref*ref;
            noise += diff*diff;
            worst = std::max(worst,std::abs(diff));
        }
    }
    double rel = std::sqrt(noise/power);
    changed |= rel > 1e-4;
    printf("T=%d C=%d/%d K=%d d=%d rel=%.6g peak=%.6g\n", s.t,s.ic,s.oc,s.k,s.dil,rel,worst);
    if (output) output->assign((const float *)y->data, (const float *)y->data + n*s.oc);
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    if (!allow_mixed) return rel < 1.e-5;
    if (quantized) return rel < 0.035 && worst < 0.12;
    return rel < 0.006 && worst < 0.015;
}

#ifdef GGML_CPU_CONV_DIRECT_1D_FFN
static bool check_ffn(ggml_backend_t be, int t, int in, int out, bool half, bool supported) {
    auto * ctx = ggml_init({8*1024*1024, nullptr, true});
    auto * w = ggml_new_tensor_3d(ctx, half ? GGML_TYPE_F16 : GGML_TYPE_F32, 3, in, out);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, t, in);
    auto * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out);
    auto * kernel = half ? ggml_cast(ctx,w,GGML_TYPE_F32) : w;
    auto * reference = ggml_conv_direct_1d(ctx,kernel,x,b,1,1,0.f);
    auto * candidate = ggml_conv_direct_1d(ctx,kernel,x,b,1,1,0.f);
    auto * other = ggml_conv_direct_1d(ctx,kernel,x,b,1,1,.1f);
    if (ggml_cpu_conv_direct_1d_use_ffn(other) || ggml_cpu_conv_direct_1d_use_ffn(candidate) != supported ||
        candidate->src[0] != (supported ? w : kernel) || reference->src[0] != kernel) return false;
    auto * graph = ggml_new_graph(ctx);
    ggml_set_output(reference);
    ggml_build_forward_expand(graph,reference);
    ggml_build_forward_expand(graph,candidate);
    auto * alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(alloc,graph)) return false;
    std::mt19937 gen(832);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    for (auto * a : {x,b,w}) {
        std::vector<float> data(ggml_nelements(a));
        for (auto & v : data) v = dist(gen) * (a == w ? .03f : 1.f);
        if (a->type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(data.data(),(ggml_fp16_t *)a->data,data.size());
        } else {
            ggml_backend_tensor_set(a,data.data(),0,ggml_nbytes(a));
        }
    }
    std::vector<float> first;
    for (int threads : {1,3}) {
        ggml_backend_cpu_set_n_threads(be,threads);
        if (ggml_backend_graph_compute(be,graph) != GGML_STATUS_SUCCESS) return false;
        auto * ref = (const float *)reference->data;
        auto * y = (const float *)candidate->data;
        double err = 0, power = 0;
        for (int i = 0; i < t*out; ++i) {
            err += (ref[i] - y[i]) * (ref[i] - y[i]);
            power += ref[i]*ref[i];
        }
        std::printf("ffn T=%d I=%d O=%d half=%d nth=%d rel=%.6g\n", t,in,out,half,threads,std::sqrt(err/power));
        if (!(err < 2.5e-11 * power)) return false;
        if (first.empty()) first.assign(y,y+t*out);
        else if (!std::equal(first.begin(),first.end(),y)) return false;
    }
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return true;
}
#endif

int main() {
    setenv("GSV_V2_CPU","1",1);
    unsetenv("GSV_V2_FILTERS");
    ggml_backend_t be = ggml_backend_cpu_init();
    if (!be) return 1;
    const shape cases[] = {
        {67,7,13,5,4,2,true,true,1.f,.1f,.1f}, // fallback
        {192,16,20,2,1,1,false,true,1.f/3,.1f,0},
        {251,32,12,4,1,1,true,false,1.f,.1f,0},
        {517,32,64,5,10,5,false,true,1.f,0,.1f},
        {8193,16,16,3,5,5,true,true,1.f,0,0},
        {4097,16,16,11,25,5,true,false,1.f,.1f,.1f}, // 1-sample final block
        {6145,32,32,7,9,3,false,true,1.f,.1f,0},
        {2047,64,64,11,5,1,true,true,1.f,0,0},
        {2048,64,64,11,5,1,true,true,1.f,0,0},
        {2063,64,64,11,25,5,true,true,1.f,0,0},
        {2321,96,96,7,3,1,false,false,1.f,.1f,.1f},
        {4093,48,48,7,3,1,true,true,1.f,0,0},
        {2112,48,48,3,1,1,false,true,1.f,.1f,.1f}, // Winograd, multiple of 192
        {2113,96,96,3,1,1,true,true,1.f,0,0},
        {2311,64,64,3,1,1,false,false,1.f,.1f,.1f},
        {2967,128,128,11,5,1,true,true,1.f,0,0}, // 3M, multiple input batches
        {2048,192,192,7,9,3,true,true,1.f,.1f,.1f,4}, // multiple weight and input batches
        {2048,32,32,11,5,1,false,true,1.f,.1f,.1f},
        {2099,64,64,3,3,3,false,true,1.f,.1f,.1f},
        {2100,192,192,3,5,5,false,false,1.f,.1f,.1f},
        {2101,48,48,3,5,5,true,true,1.f,.1f,.1f,4},
        {2112,64,64,3,3,3,true,true,1.f,0,0},
        {2051,64,64,1,0,1,false,true,1.f/3,.1f,0},
        {193,768,1920,2,1,1,false,true,1.f,.1f,0},
        {8013,48,48,11,25,5,false,true,1.f,.1f,.1f},
        {9437,64,64,7,9,3,true,true,1.f,0,0},
        {16917,48,48,11,25,5,true,true,1.f,0,0,2}, // full FFT panels plus a partial group
        {25223,48,48,7,9,3,false,true,1.f,.1f,0,4},
        {8241,64,64,3,5,5,true,false,1.f,0,.1f,3}, // uneven Winograd strips
        {6961,32,32,11,5,1,true,true,1.f,0,0,3},
        {4157,24,24,11,15,3,true,true,1.f,.1f,0,4}, // ProPlus, final 8 weights
    };
    bool changed = false;
    // Other graphs and precision-sensitive layers share the same ggml op.
    if (!check(be,cases[1],changed,false) || changed) return 3;
    setenv("GSV_V2_CPU","0",1);
    if (!check(be,cases[1],changed) || changed) return 4;
    setenv("GSV_V2_CPU","1",1);
    bool mixed = false;
#if defined(__x86_64__) && defined(__GNUC__) && \
        ((defined(__clang__) && __clang_major__ >= 15) || (!defined(__clang__) && __GNUC__ >= 11))
    mixed = ggml_cpu_has_avx2() && __builtin_cpu_supports("avx512bf16") &&
            __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq");
#endif
#ifdef GGML_CPU_CONV_DIRECT_1D_FFN
    if (!check_ffn(be,113,192,768,true,mixed) || !check_ffn(be,129,768,192,true,mixed) ||
        !check_ffn(be,644,192,768,false,mixed) || !check_ffn(be,768,768,192,false,mixed)) return 9;
#endif
    for (int i=0; i<int(sizeof(cases)/sizeof(*cases)); ++i) {
        ggml_backend_cpu_set_n_threads(be,cases[i].threads ? cases[i].threads : 1+i%2);
        changed = false;
        if (!check(be,cases[i],changed)) return 1;
        if (changed != (mixed && i != 0)) {
            std::fprintf(stderr,"Unexpected mixed precision dispatch for case %d. Check patch 0006.\n",i);
            return 2;
        }
    }
    // Test the explicit opt-in independently of the packed large filters.
    // Both the reference and the candidate are checked against scalar FP64.
    bool vnni = false;
#if defined(__x86_64__) && defined(__GNUC__) && \
        ((defined(__clang__) && __clang_major__ >= 15) || (!defined(__clang__) && __GNUC__ >= 11))
    vnni = mixed && __builtin_cpu_supports("avx512vnni");
#endif
    const shape fast[] = {
        {257,128,256,2,1,1,false,true,1.f/3,.1f,0},
        {385,128,64,4,2,1,false,false,1.f/3,.1f,0},
        {2048,48,48,3,1,1,true,true,1.f,0,0},
        {2119,64,64,3,3,3,false,false,1.f,.1f,.1f},
        {2441,96,96,3,5,5,true,true,1.f,0,0},
#if GGML_CPU_CONV_DIRECT_1D_TILES >= 2
        {4099,32,32,3,3,3,false,true,1.f,.1f,.1f},
#endif
        {4193,16,16,3,5,5,false,true,1.f,.1f,.1f},
        {8193,24,24,7,9,3,true,true,1.f,0,0},
        {6117,24,24,11,25,5,false,false,1.f,.1f,.1f},
    };
    for (const shape & s : fast) {
        std::vector<float> original, candidate, parallel;
        const int origin = 2047;
        ggml_backend_cpu_set_n_threads(be,1);
        setenv("GSV_V2_FILTERS","q8",1);
        if (!check(be,s,changed,true,&original,origin)) return 5;
        setenv("GSV_V2_FILTERS","q8-fast",1);
        if (!check(be,s,changed,true,&candidate,origin,true)) return 6;
        if ((candidate != original) != vnni) {
            std::fprintf(stderr,"unexpected fast convolution dispatch for C=%d K=%d\n",s.ic,s.k);
            return 7;
        }
        ggml_backend_cpu_set_n_threads(be,2);
        if (!check(be,s,changed,true,&parallel,origin,true) || candidate != parallel) return 8;
    }
    ggml_backend_free(be);
    return 0;
}
