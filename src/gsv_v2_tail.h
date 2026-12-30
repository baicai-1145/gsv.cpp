#pragma once

// Optional CPU decoder for the last stages of a v2 generator. One file serves
// all compatible checkpoints. Its probes and parameters are immutable.
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace gsv_v2_tail {
inline bool compatible(int channels, const std::vector<int> & rates,
                       const std::vector<int> & kernels, const std::vector<int> & dilations, int branches) {
    return (channels == 512 || channels == 768) && branches == 3 &&
           kernels == std::vector<int>{channels == 768 ? 20 : 16,16,8,2,2} &&
           rates == std::vector<int>{10,8,2,2,2} && dilations == std::vector<int>{1,3,5};
}

struct comparison {
    double snr = -INFINITY;
    double high_snr = -INFINITY;
    bool silent = false;
    bool ok() const { return snr >= 25 && high_snr >= 12; }
};

// A broadband SNR can hide large changes on narrow-band voices. Also compare
// the high frequencies using an eighth difference. Only used on the first
// real window, with the original generator still present in the graph.
inline comparison inspect(const float * ref, const float * alt, size_t n) {
    if (!ref || !alt || n < 9) return {};
    auto high = [](const float * v) {
        return (v[0]+v[8]) - 8.*(v[1]+v[7]) + 28.*(v[2]+v[6]) - 56.*(v[3]+v[5]) + 70.*v[4];
    };
    double signal = 0, error = 0, hi = 0, noise = 0;
    for (size_t i = 0; i < n; ++i) {
        const double a = ref[i], e = a - alt[i];
        signal += a*a;
        error += e*e;
        if (i >= 8) {
            const double b = high(ref + i - 8), d = b - high(alt + i - 8);
            hi += b*b;
            noise += d*d;
        }
    }
    if (!std::isfinite(signal + error + hi + noise)) return {};
    if (signal < n*1e-8 || hi == 0) return {-INFINITY, -INFINITY, true};
    return {10*std::log10(signal/(error + 1e-20)), 10*std::log10(hi/(noise + 1e-20))};
}

// Solve (G + lambda I) X = B for a small symmetric positive definite G.
// The Gram matrix is row-major, right sides and results are column-major.
inline bool project(const std::vector<float> & gram, const std::vector<float> & rhs,
                       double lambda, std::vector<double> & out) {
    const int n = (int)std::sqrt(gram.size());
    if (n <= 0 || size_t(n)*n != gram.size() || rhs.empty() || rhs.size()%n || !(lambda > 0) || !std::isfinite(lambda)) return false;
    std::vector<double> l(gram.size());
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double a = gram[i*n+j];
            for (int k = 0; k < j; ++k) a -= l[i*n+k]*l[j*n+k];
            if (!std::isfinite(a)) return false;
            if (i == j) {
                if (!(a + lambda > 0)) return false;
                l[i*n+j] = std::sqrt(a + lambda);
            } else {
                l[i*n+j] = a/l[j*n+j];
            }
        }
    }
    out.assign(rhs.begin(), rhs.end());
    for (size_t s = 0; s < out.size(); s += n) {
        double * x = out.data() + s;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < i; ++j) x[i] -= l[i*n+j]*x[j];
            x[i] /= l[i*n+i];
        }
        for (int i = n-1; i >= 0; --i) {
            for (int j = i+1; j < n; ++j) x[i] -= l[j*n+i]*x[j];
            x[i] /= l[i*n+i];
            if (!std::isfinite(x[i])) return false;
        }
    }
    return true;
}

struct network {
    // All time axes in the projection have a rate of 8 kHz.
    static constexpr int probe_len = 3072;
    static constexpr int probes = 4;
    static constexpr int margin = 48;
    network() = default;
    network(const network &) = delete;
    network & operator=(const network &) = delete;

    ggml_context * weights = nullptr;
    ggml_context * work = nullptr;
    ggml_tensor * probe = nullptr;
    ggml_tensor * key = nullptr;
    ggml_tensor * correction[3] = {};
    ggml_tensor * taps[3] = {};
    const float * center = nullptr;
    const float * scale = nullptr;
    const float * params = nullptr;
    struct layer { ggml_tensor * w, * b; };
    std::vector<layer> layers;
    std::vector<int> dilation;
    std::vector<float> data;
    int cut = 0, dim = 0, rank = 0;
    int stage() const { return cut % 10; }
    bool keep_branch() const { return cut >= 30; }
    int phases() const { return stage() == 3 ? 2 : 1; }

    int radius() const {
        // Input/output convolutions, residual pairs, and the 49-tap high pass.
        int r = 2 + 24;
        for (int d : dilation) r += d + 1;
        return r*phases() + phases()-1;
    }

    ~network() {
        if (work) ggml_free(work);
        if (weights) ggml_free(weights);
    }

    bool load(const char * path, int channels) {
        if (weights || !path || !*path) return false;
        const auto close_file = [](FILE * f) { std::fclose(f); };
        std::unique_ptr<FILE, decltype(close_file)> f(std::fopen(path, "rb"), close_file);
        if (!f || std::fseek(f.get(), 0, SEEK_END)) return false;
        const long size = std::ftell(f.get());
        // The largest v1 probe and network together occupy under 8 MiB.
        if (size < 24 || size > 8*1024*1024 || std::fseek(f.get(), 0, SEEK_SET)) return false;
        uint64_t header[3];
        if (std::fread(header, sizeof(header), 1, f.get()) != 1 ||
            std::memcmp(header, "GGUF", 4) != 0 || header[1] > 25 || header[2] > 64 ||
            std::fseek(f.get(), 0, SEEK_SET)) return false;
        // Parse just the metadata first. Never allocate a tensor based on
        // unchecked dimensions supplied by an optional side file.
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
            gguf_init_from_file_ptr(f.get(), {true, &weights}), gguf_free);
        const auto * meta = file.get();
        if (!weights || !meta) return false;
        auto number = [&](const char * name) -> int {
            int id = gguf_find_key(meta, name);
            return id < 0 || gguf_get_kv_type(meta,id) != GGUF_TYPE_UINT32 ? -1 : (int)gguf_get_val_u32(meta,id);
        };
        if (number("gsv-v2-tail.version") != 1 || number("gsv-v2-tail.channels") != channels) return false;
        cut = number("gsv-v2-tail.cut");
        if ((channels != 512 && channels != 768) || (cut != 33 && cut != 32 && cut != 3)) return false;
        int id = gguf_find_key(meta, "gsv-v2-tail.dilation");
        if (id < 0 || gguf_get_kv_type(meta,id) != GGUF_TYPE_STRING) return false;
        std::string d = gguf_get_val_str(meta,id);
        if (d == "1,3,5") dilation = {1,3,5};
        else if (d == "1,2,4,2") dilation = {1,2,4,2};
        else if (d == "1,3,5,3") dilation = {1,3,5,3};
        else return false;
        if (gguf_get_n_tensors(meta) != 9 + 4*(int)dilation.size()) return false;
        const size_t start = gguf_get_data_offset(meta);
        if (start >= size_t(size) || (size - start) % sizeof(float)) return false;
        data.resize((size - start)/sizeof(float));
        if (std::fseek(f.get(), (long)start, SEEK_SET) ||
            std::fread(data.data(), sizeof(float), data.size(), f.get()) != data.size()) return false;

        auto tensor = [&](const std::string & name, int a, int b=1, int c=1) -> ggml_tensor * {
            auto * t = ggml_get_tensor(weights, name.c_str());
            const int64_t index = gguf_find_tensor(meta, name.c_str());
            if (!t || index < 0 || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
                t->ne[0] != a || t->ne[1] != b || t->ne[2] != c || t->ne[3] != 1) return nullptr;
            const size_t offset = gguf_get_tensor_offset(meta, index);
            if (offset > size - start || offset % sizeof(float) || ggml_nbytes(t) > size - start - offset)
                return nullptr;
            float * p = data.data() + offset/sizeof(float);
            for (int i = 0; i < a*b*c; ++i) if (!std::isfinite(p[i])) return nullptr;
            t->data = p;
            return t;
        };
        auto * first = ggml_get_tensor(weights, "tail.layer0.weight");
        key = ggml_get_tensor(weights, "tail.projection");
        if (!first || !key || (first->ne[2]!=48 && first->ne[2]!=64) ||
                (key->ne[1]!=96 && key->ne[1]!=128)) return false;
        dim = first->ne[2];
        rank = key->ne[1];
        const int in = channels/8 * (keep_branch() ? 2 : 1);
        auto * a = tensor("tail.center", in);
        auto * b = tensor("tail.scale", in);
        auto * p = tensor("tail.params", 3);
        probe = tensor("tail.probe", probes*probe_len*phases(), channels/(8*phases()));
        if (!a || !b || !p || !probe || !tensor("tail.projection",3*dim,rank)) return false;
        center = (const float *)a->data;
        scale = (const float *)b->data;
        params = (const float *)p->data;
        if (!(params[0]>0 && params[1]>0 && params[2]>0)) return false;
        for (int i = 0; i < in; ++i) if (!(scale[i] > 0)) return false;
        auto conv = [&](const std::string & name, int ic, int oc) {
            layers.push_back({tensor(name+".weight",3,ic,oc),tensor(name+".bias",oc)});
        };
        for (int i=0; i<=int(dilation.size())*2; ++i)
            conv("tail.layer"+std::to_string(i),i?dim:in,dim);
        conv("tail.out",dim,4);
        for (auto v:layers) if (!v.w || !v.b) return false;
        work = ggml_init({64*1024,nullptr,false});
        if (!work) return false;
        for (auto & t:correction) t = ggml_new_tensor_3d(work,GGML_TYPE_F32,1,dim,4);
        return true;
    }

    static void pack(ggml_tensor * out, int ith, int nth, void * data) {
        const auto * net = static_cast<const network *>(data);
        const int T=out->ne[0], C=out->ne[1], r=out->src[0]->ne[0]/T;
        const int width=out->src[0]->ne[1]*r;
        for (int i=ith; i<C; i+=nth) {
            const size_t index = size_t(i%width/r)*T*r+i%r;
            auto * x = (const float *)out->src[0]->data+index;
            auto * dst = (float *)out->data+size_t(i)*T;
            float m=net->center[i], s=net->scale[i];
            if (i<width) {
                for (int t=0; t<T; ++t) dst[t]=(x[t*r]-m)*s;
            } else {
                auto * y = (const float *)out->src[1]->data+index;
                for (int t=0; t<T; ++t) dst[t]=(y[t*r]-x[t*r]-m)*s;
            }
        }
    }

    template<class F>
    static void highpass(const float * x, int n, F emit) {
        int lo=0, hi=0;
        double sum=0;
        for (int t=0; t<n; ++t) {
            while (hi<std::min(n,t+25)) sum+=x[hi++];
            while (lo<t-24) sum-=x[lo++];
            emit(t,x[t]-float(sum/(hi-lo)));
        }
    }

    static void restore(ggml_tensor * wav, int ith, int nth, void *) {
        int n=wav->ne[0]/4;
        auto * dst=(float *)wav->data;
        for (int j=ith; j<4; j+=nth) {
            auto * pred=(const float *)wav->src[0]->data+j*n;
            auto * r=(const float *)wav->src[1]->data+j*n;
            highpass(r,n,[&](int t,float a){ dst[4*t+j]=std::tanh(pred[t]+a); });
        }
    }

    ggml_tensor * run(ggml_context * c, ggml_tensor * x, ggml_tensor * k11, bool conditioning) {
        if (!x || x->type != GGML_TYPE_F32 || x->ne[0] <= 0 || x->ne[0] % phases() ||
            !ggml_is_matrix(x) || !ggml_is_contiguous(x) || (k11 != nullptr) != keep_branch() ||
            x->ne[1]*phases()*(k11 ? 2 : 1) != layers[0].w->ne[1] ||
            (k11 && (k11->type != x->type || !ggml_are_same_shape(x,k11) || !ggml_is_contiguous(k11))))
            return nullptr;
        const int n = int(x->ne[0]/phases());
        ggml_tensor * src[]={x,k11};
        auto * packed=ggml_custom_4d(c,GGML_TYPE_F32,n,layers[0].w->ne[1],1,1,src,k11?2:1,
                                      pack,GGML_N_TASKS_MAX,this);
        int i=0;
        auto apply = [&](ggml_tensor * w, ggml_tensor * in, ggml_tensor * b, ggml_tensor * res,
                         int d, float slope, float pre, const char * name, bool mixed) {
            auto * out = ggml_conv_direct_1d_fused(c, w, in, b, res, d, d ? d : 1, slope, 1.f, pre);
#ifdef GGML_CONV_DIRECT_1D_MIXED
            if (mixed) ggml_conv_direct_1d_set_mixed(out);
#else
            (void)mixed;
#endif
            ggml_set_name(out, name);
            return out;
        };
        auto conv=[&](ggml_tensor * in, ggml_tensor * res, int d, float slope, float pre, bool mixed=true) {
            auto l=layers[i++];
            return apply(l.w, in, l.b, res, d, slope, pre, "tail", mixed);
        };
        auto * y=conv(packed,nullptr,1,0,0);
        ggml_tensor * delta=nullptr;
        auto tap=[&](int j) {
            if (!conditioning) delta = apply(correction[j], y, nullptr, delta, 0, 0, .1f, "tail.corr", false);
            else {
                taps[j]=y;
                ggml_set_output(y);
            }
        };
        tap(0);
        for (int d:dilation) {
            auto * tmp=conv(y,nullptr,d,.1f,.1f);
            y=conv(tmp,y,1,0,0);
            if (i==5) tap(1);
        }
        tap(2);
        auto * pred=conv(y,nullptr,1,0,.1f,false);
        if (conditioning) return pred;
        ggml_tensor * args[]={pred,delta};
        return ggml_custom_4d(c,GGML_TYPE_F32,n*4,1,1,1,args,2,restore,GGML_N_TASKS_MAX,nullptr);
    }

    double condition(const ggml_tensor * reference, const ggml_tensor * prediction) {
        // Four fixed probes, never the user's reference or generated speech.
        // Two predict the output projection, two independently check it.
        constexpr int len = probe_len, n = len*probes, train = len*2;
        auto valid = [](const ggml_tensor * t, int nt, int nc) {
            return t && t->data && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                   t->ne[0] == nt && t->ne[1] == nc && ggml_nelements(t) == nt*nc;
        };
        if (!valid(reference, 4*n, 1) || !valid(prediction, n, 4)) return -1;
        for (auto * t : taps) if (!valid(t, n, dim)) return -1;
        auto * ref=(const float *)reference->data;
        auto * pred=(const float *)prediction->data;
        auto * proj=(const float *)key->data;
        std::vector<float> q(size_t(n)*rank), tmp(n), power(train);
        for (int j=0; j<3*dim; ++j) {
            auto * values=(const float *)taps[j/dim]->data+(j%dim)*n;
            for (int t=0; t<n; ++t) tmp[t]=values[t]<0?.1f*values[t]:values[t];
            for (int i=0; i<rank; ++i) {
                float a=proj[i*(3*dim)+j];
                float * dst=q.data()+i*n;
                for (int t=0; t<n; ++t) dst[t]+=a*tmp[t];
            }
        }
        const float dc2=params[2]*params[2];
        for (int t=margin; t<train-margin; ++t) {
            if (t%len<margin || t%len>=len-margin) continue;
            float s=0;
            for (int i=4*(t-32); i<4*(t+33); ++i) s+=ref[i]*ref[i];
            power[t]=std::sqrt(dc2/(dc2+s/260.f));
        }
        std::vector<float> z((rank+4)*train), gram(rank*rank), rhs(4*rank);
        for (int i=0; i<rank+4; ++i) {
            const int j=i-rank;
            const float * col;
            if (j<0) col=q.data()+i*n;
            else {
                for (int t=0; t<train; ++t)
                    tmp[t]=std::atanh(std::clamp(ref[t*4+j],-.998f,.998f))-pred[j*n+t];
                col=tmp.data();
            }
            highpass(col,train,[&](int t,float a) {z[i*train+t]=a*power[t];});
        }
        double trace=0;
        for (int i=0; i<rank; ++i) {
            for (int j=i; j<rank+4; ++j) {
                const float * a=z.data()+i*train, * b=z.data()+j*train;
                double dot=0;
                for (int t=0; t<train; ++t) dot+=a[t]*b[t];
                if (j==i) trace+=dot;
                if (j<rank) gram[j*rank+i]=float(dot);
                else rhs[(j-rank)*rank+i]=float(dot);
            }
        }
        std::vector<double> coeff;
        if (!project(gram,rhs,trace*params[0]/rank+.0001,coeff)) return -1;
        for (double & a:coeff) a*=params[1];
        double signal=0,error=0;
        for (int p=0; p<4; ++p) {
            for (int j=0; j<3*dim; ++j) {
                double d=0;
                for (int i=0; i<rank; ++i) d+=coeff[p*rank+i]*proj[i*(3*dim)+j];
                if (!std::isfinite(float(d))) return -1;
                ((float *)correction[j/dim]->data)[p*dim+j%dim]=float(d);
            }
            std::fill(tmp.begin(),tmp.end(),0);
            for (int i=0; i<rank; ++i) {
                float v=float(coeff[p*rank+i]);
                for (int t=train; t<n; ++t) tmp[t]+=v*q[i*n+t];
            }
            highpass(tmp.data(),n,[&](int t, float v) {
                if (t<train || t%len<margin || t%len>=len-margin) return;
                double y=ref[4*t+p], e=std::tanh(pred[p*n+t]+v)-y;
                error+=e*e;
                signal+=y*y;
            });
        }
        for (auto & t : taps) t = nullptr;
        return 10*std::log10(signal/(error+1e-20));
    }
};

} // namespace gsv_v2_tail
