// Compare the optional cached filter with a fresh transform on each graph.
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#ifndef GGML_CPU_CONV_DIRECT_1D_CACHE
int main() { return 77; }
#else

static bool check(ggml_backend_t be, int channels, int k, int d, int n, int threads, bool quant) {
    auto * ctx = ggml_init({96u << 20, nullptr, false});
    auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, channels, channels);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, channels);
    auto * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
    auto * r = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, channels);
    std::mt19937 gen(23);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    auto fill = [&](ggml_tensor * t, float s) {
        for (int i=0; i<ggml_nelements(t); ++i) ((float *)t->data)[i] = s * dist(gen);
    };
    fill(w,1.f/std::sqrt(float(k*channels)));
    fill(b,.01f);
    fill(r,.05f);
    auto * packed = ggml_cpu_conv_direct_1d_cache(ctx,w,quant);
    if (!packed || !ggml_cpu_conv_direct_1d_pack(packed,w)) return false;
    ggml_backend_cpu_set_n_threads(be,threads);
    for (int pass=0; pass<2; ++pass) {
        fill(x,pass ? .5f : 1.f);
        // An impulse at the last sample exercises the partial tile.
        ((float *)x->data)[n-1] = 2.f;
        auto graph = [&](bool cached) {
            auto * y = ggml_conv_direct_1d_fused(ctx,w,x,pass ? nullptr : b,pass ? r : nullptr,
                            k/2*d,d,pass ? 0.f : .1f,1.f,pass ? 0.f : .1f);
            ggml_conv_direct_1d_set_mixed(y);
            if (cached) ggml_cpu_conv_direct_1d_use_cache(y,packed);
            auto * g = ggml_new_graph(ctx);
            ggml_build_forward_expand(g,y);
            return ggml_backend_graph_compute(be,g) == GGML_STATUS_SUCCESS ? (float *)y->data : nullptr;
        };
        const float * a = graph(false);
        const float * y = graph(true);
        if (!a || !y) return false;
        double signal=0, noise=0, peak=0;
        for (int j=0; j<n*channels; ++j) {
            double e = double(a[j])-y[j];
            signal += double(a[j])*a[j];
            noise += e*e;
            peak = std::max(peak,std::abs(e));
        }
        const double rel = std::sqrt(noise/signal);
        const bool lossy = quant && n>=2048;
        if (!(lossy ? rel>0 && rel<.016 && peak<.04 : rel==0)) {
            std::fprintf(stderr,"packed conv C=%d K=%d d=%d n=%d q8=%d pass=%d rel=%g peak=%g\n",
                         channels,k,d,n,int(quant),pass,rel,peak);
            return false;
        }
    }
    ggml_free(ctx);
    return true;
}

// A cache belongs to one immutable filter. The byte count alone cannot
// distinguish K=7 from K=11, or two layers with the same shape.
static bool check_binding() {
    auto * ctx = ggml_init({8u << 20,nullptr,false});
    auto filter = [&](int k) {return ggml_new_tensor_3d(ctx,GGML_TYPE_F32,k,64,64);};
    auto * w = filter(7);
    auto * other = filter(7);
    auto * longer = filter(11);
    auto * cache = ggml_cpu_conv_direct_1d_cache(ctx,w,false);
    auto * x = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,2048,64);
    auto accepts = [&](ggml_tensor * weight) {
        auto * y = ggml_conv_direct_1d(ctx,weight,x,nullptr,weight->ne[0]/2,1,0.f);
        ggml_cpu_conv_direct_1d_use_cache(y,cache);
        return y->src[4] == cache;
    };
    ggml_set_zero(w);
    const bool ok = cache && !accepts(w) && !ggml_cpu_conv_direct_1d_pack(cache,longer) &&
                    ggml_cpu_conv_direct_1d_pack(cache,w) && accepts(w) &&
                    !accepts(longer) && !accepts(other);
    ggml_free(ctx);
    if (!ok) std::fprintf(stderr,"uninitialized or wrong filter cache accepted\n");
    return ok;
}

#ifdef GGML_CONV_DIRECT_1D_ORIGIN
// The same interior samples should not depend on the decoder's window
// boundaries. Exercise negative starts, partial tiles and dilated phases.
static bool check_origin(ggml_backend_t be, int k, int d, bool quant, int offset) {
    constexpr int channels = 64, n = 7805;
    const int m = n - offset - 51;
    auto * ctx = ggml_init({48u << 20, nullptr, false});
    auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, channels, channels);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, channels);
    auto * crop = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, channels);
    std::mt19937 rng(117);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    for (int i=0; i<ggml_nelements(w); ++i) ((float *)w->data)[i] = .02f*dist(rng);
    for (int i=0; i<n*channels; ++i) ((float *)x->data)[i] = dist(rng);
    for (int c=0; c<channels; ++c)
        std::copy_n((float *)x->data + c*n + offset, m, (float *)crop->data + c*m);
    auto * packed = quant ? ggml_cpu_conv_direct_1d_cache(ctx,w,true) : nullptr;
    if (quant && (!packed || !ggml_cpu_conv_direct_1d_pack(packed,w))) return false;
    auto compute = [&](ggml_tensor * src, int origin) {
        auto * y = ggml_conv_direct_1d_fused(ctx,w,src,nullptr,src,k/2*d,d,0.f,1.f,.1f);
        ggml_conv_direct_1d_set_mixed(y);
        ggml_conv_direct_1d_set_origin(y,origin);
        if (packed) ggml_cpu_conv_direct_1d_use_cache(y,packed);
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph,y);
        return ggml_backend_graph_compute(be,graph) == GGML_STATUS_SUCCESS ? (float *)y->data : nullptr;
    };
    ggml_backend_cpu_set_n_threads(be, (offset & 1) + 1);
    const float * full = compute(x,0);
    const float * part = compute(crop,offset);
    if (!full || !part) return false;
    // A transform window can see padding even if the kernel itself cannot.
    const int halo = 32*d;
    for (int c=0; c<channels; ++c) {
        for (int i=0; i<m; ++i) {
            const float a = part[c*m+i];
            const bool interior = i>=halo && i<m-halo;
            if (!std::isfinite(a) || (interior && std::abs(a-full[c*n+offset+i]) > 1e-5f)) {
                std::fprintf(stderr,"misaligned conv K=%d d=%d q8=%d origin=%d position=%d\n",
                             k,d,int(quant),offset,i);
                return false;
            }
        }
    }
    ggml_free(ctx);
    return true;
}
#endif

#ifdef GGML_CPU_CONV_DIRECT_1D_TILES
#if GGML_CPU_CONV_DIRECT_1D_TILES >= 5
static bool check_phases(ggml_backend_t be, int stride) {
    auto * ctx = ggml_init({16u << 20, nullptr, false});
    const int c = 96, n = 2053/stride + 1;
    ggml_tensor * groups[2];
    for (int j = 0; j < 2; ++j) {
        int pitch = n + 2 - j;
        auto * a = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,pitch,c*stride/2);
        groups[j] = ggml_view_2d(ctx,a,n,c*stride/2,a->nb[1],j*sizeof(float));
        for (int i = 0; i < c*stride/2; ++i)
            for (int t = 0; t < n; ++t)
                ((float *)a->data)[i*pitch+t+j] = (j*stride/2+i/c) + stride*(t+n*(i%c));
    }
    if (ggml_cpu_conv_direct_1d_phase_tiles(ctx,groups,2,n+1,c) ||
        ggml_cpu_conv_direct_1d_phase_tiles(ctx,groups,2,n,80)) return false;
    auto * y = ggml_cpu_conv_direct_1d_phase_tiles(ctx,groups,2,n,c);
    auto * z = ggml_cpu_conv_direct_1d_from_tiles(ctx,y,nullptr);
    if (!z || z->ne[0] != n*stride || z->ne[1] != c) return false;
    auto * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g,z);
    ggml_backend_cpu_set_n_threads(be,2);
    bool ok = ggml_backend_graph_compute(be,g) == GGML_STATUS_SUCCESS;
    for (int i = 0; ok && i < n*stride*c; ++i) ok = ((float *)z->data)[i] == float(i);
    ggml_free(ctx);
    return ok;
}
#endif

static bool check_tiles(ggml_backend_t be, int c, int k, int d, int n, int threads, int offset) {
    setenv("GSV_V2_FILTERS", k == 3 ? "q8-fast" : "q8", 1);
    auto * ctx = ggml_init({96u << 20, nullptr, false});
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, c);
    auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, c, c);
    auto * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c);
    auto * packed = ggml_cpu_conv_direct_1d_cache(ctx, w, true);
    auto * tiles = ggml_cpu_conv_direct_1d_tile_cache(ctx, w);
    auto * input = ggml_cpu_conv_direct_1d_to_tiles(ctx, x);
    if ((!packed && k != 3) || !tiles || !input || input->ne[0] != 16 || input->ne[1] != n || input->ne[2] != c/16)
        return false;
    auto first = [&](ggml_tensor * cache) {
        return ggml_cpu_conv_direct_1d_tiled(ctx, w, cache, input, b, nullptr, d, .1f, .1f);
    };
    if (first(tiles)) return false;
    std::mt19937 gen(1157);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    auto fill = [&](ggml_tensor * t, float s) {
        for (int i=0; i<ggml_nelements(t); ++i) ((float *)t->data)[i] = s * dist(gen);
    };
    fill(w, 1.f/std::sqrt(float(k*c)));
    fill(b, .02f);
    if ((packed && !ggml_cpu_conv_direct_1d_pack(packed,w)) ||
        !ggml_cpu_conv_direct_1d_pack(tiles,w) || first(packed)) return false;

    auto * a = ggml_conv_direct_1d_fused(ctx, w, x, b, nullptr, (k/2)*d, d, .1f, 1.f, .1f);
    auto * ref = ggml_conv_direct_1d_fused(ctx, w, a, nullptr, x, k/2, 1, 0.f, 1.f, 0.f);
    ggml_cpu_conv_direct_1d_use_cache(a, tiles);
    if (a->src[4]) return false;
    for (auto * op : {a,ref}) {
        ggml_conv_direct_1d_set_mixed(op);
        ggml_cpu_conv_direct_1d_use_cache(op, packed);
    }
    auto * u = first(tiles);
    if (!u) return false;
#if GGML_CPU_CONV_DIRECT_1D_TILES >= 3
    // The packed form must be usable without keeping the dense filter alive.
    if (u->src[0]->src[0] != tiles) {
        std::fprintf(stderr, "tiled convolution retains its dense filter\n");
        return false;
    }
    // Fold to a temporary host array, then build with just the descriptor.
    auto * desc = ggml_init({1u << 16, nullptr, true});
    auto * shape = ggml_dup_tensor(desc, w);
    auto * streamed = ggml_cpu_conv_direct_1d_tile_cache(ctx, shape);
    const auto * src = (const float *)w->data;
    const size_t count = ggml_nelements(w);
    if (!streamed || ggml_cpu_conv_direct_1d_pack_tiles(streamed, w, src, count) ||
        ggml_cpu_conv_direct_1d_pack_tiles(streamed, shape, src, count-1) ||
        !ggml_cpu_conv_direct_1d_pack_tiles(streamed, shape, src, count) ||
        first(streamed)) return false;
    u = ggml_cpu_conv_direct_1d_tiled(ctx, shape, streamed, input, b, nullptr, d, .1f, .1f);
    if (!u || u->src[0]->src[0] != streamed || shape->data) return false;
    ggml_free(desc);
#endif
    auto * v = ggml_cpu_conv_direct_1d_tiled(ctx, w, tiles, u, nullptr, input, 1, 0.f, 0.f);
    if (!v) return false;
    bool fused = false;
#if GGML_CPU_CONV_DIRECT_1D_TILES >= 5
    if (ggml_cpu_conv_direct_1d_tile_add(u,input) || ggml_cpu_conv_direct_1d_tile_add(v,x)) return false;
    fused = ggml_cpu_conv_direct_1d_tile_add(v,input);
    if (fused != (k != 3) || ggml_cpu_conv_direct_1d_tile_add(v,input)) return false;
#endif
    auto * y = ggml_cpu_conv_direct_1d_from_tiles(ctx, v, fused ? nullptr : x);
    auto * copy = ggml_cpu_conv_direct_1d_from_tiles(ctx, input, nullptr);
    if (!y || !copy || !ggml_are_same_shape(y,x)) return false;
    auto * g = ggml_new_graph(ctx);
    for (auto * out : {ref, y, copy}) ggml_build_forward_expand(g,out);
    for (int i=0; i<ggml_graph_n_nodes(g); ++i) {
        auto * op = ggml_graph_node(g,i);
        if (op->op == GGML_OP_CONV_DIRECT_1D) ggml_conv_direct_1d_set_origin(op,offset);
    }
    ggml_backend_cpu_set_n_threads(be,threads);
    bool ok = true;
    for (int pass=0; pass<2; ++pass) {
        fill(x, pass ? .5f : 1.f);
        ((float *)x->data)[n-1] = 2.f;
        if (ggml_backend_graph_compute(be,g) != GGML_STATUS_SUCCESS) return false;
        for (int j=0; j<n*c; ++j) {
            const float sample = ((const float *)x->data)[j];
            const float expected = sample + ((const float *)ref->data)[j];
            if (((const float *)copy->data)[j] != sample || ((const float *)y->data)[j] != expected) {
                std::fprintf(stderr,"channel tiles c=%d k=%d d=%d n=%d offset=%d j=%d\n",c,k,d,n,offset,j);
                ok = false;
                break;
            }
        }
    }
    ggml_free(ctx);
    return ok;
}
#endif

int main() {
    setenv("GSV_V2_CPU","1",1);
    ggml_backend_t be = ggml_backend_cpu_init();
    if (!be) return 1;
    auto * ctx = ggml_init({1u << 20,nullptr,true});
    auto shape = [&](int k,int in,int out) {return ggml_new_tensor_3d(ctx,GGML_TYPE_F32,k,in,out);};
    if (ggml_cpu_conv_direct_1d_cache(ctx,shape(3,64,64),true) ||
        ggml_cpu_conv_direct_1d_cache(ctx,shape(7,64,96),false) ||
        ggml_cpu_conv_direct_1d_cache(ctx,shape(11,24,24),true)) return 2;
    bool supported = ggml_cpu_conv_direct_1d_cache(ctx,shape(11,64,64),false) != nullptr;
    bool vnni = ggml_cpu_conv_direct_1d_cache(ctx,shape(11,64,64),true) != nullptr;
#ifdef GGML_CPU_CONV_DIRECT_1D_TILES
    if (ggml_cpu_conv_direct_1d_tile_cache(ctx,shape(7,80,80)) ||
        ggml_cpu_conv_direct_1d_to_tiles(ctx,ggml_new_tensor_2d(ctx,GGML_TYPE_F32,2047,64))) return 6;
#endif
    ggml_free(ctx);
    if (!supported) { ggml_backend_free(be); return 77; }
    if (!check_binding()) return 4;
#if GGML_CPU_CONV_DIRECT_1D_TILES >= 5
    if (vnni) for (int stride : {2,8,10}) if (!check_phases(be,stride)) return 10;
#endif
#ifdef GGML_CPU_CONV_DIRECT_1D_TILES
    if (vnni) for (int d : {1,3,5}) {
#if GGML_CPU_CONV_DIRECT_1D_TILES >= 2
        if (!check_tiles(be,32,11,d,2053,1,55) || !check_tiles(be,48,7,d,2111,2,91) ||
            !check_tiles(be,48,11,d,3057,3,125)) return 8;
#endif
        if (!check_tiles(be,64,7,d,2048,1,0) || !check_tiles(be,96,11,d,2153,2,43) ||
            !check_tiles(be,192,7,d,3261,3,1078) || !check_tiles(be,384,11,d,3307,1,75)) return 7;
#if GGML_CPU_CONV_DIRECT_1D_TILES >= 4
        if (!check_tiles(be,96,3,d,2051,2,43) || !check_tiles(be,192,3,d,3167,3,1078) ||
            !check_tiles(be,384,3,d,2739,1,131)) return 9;
#endif
    }
    unsetenv("GSV_V2_FILTERS");
#endif
#ifdef GGML_CONV_DIRECT_1D_ORIGIN
    for (int d : {1,3,5}) {
        for (int offset : {43, 1078}) {
            if (!check_origin(be,3,d,false,offset) || !check_origin(be,11,d,false,offset) ||
                (vnni && !check_origin(be,7,d,true,offset))) return 5;
        }
    }
#endif
    for (bool quant : {false,true}) {
        if (quant && !vnni) continue;
        for (int d : {1,3,5}) {
            if (!check(be,64,7,d,2047,1,quant) || !check(be,96,11,d,2049,2,quant) ||
                !check(be,192,7,d,13501,2,quant) || !check(be,384,11,d,3187,1,quant)) return 3;
        }
    }
    ggml_backend_free(be);
    std::printf("%d cached filter shapes passed with two inputs each\n",vnni ? 24 : 12);
    return 0;
}
#endif
