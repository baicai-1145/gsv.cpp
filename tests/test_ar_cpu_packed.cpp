#include "gsv_ar_cpu.h"
#include <cstdio>
#include <random>
#include <vector>
#include <cmath>

#ifdef GSV_AR_AVX
static ggml_tensor tensor(void * data, size_t unit, int d, int n, int h, int b, bool interleaved = false) {
    ggml_tensor t = {};
    t.data=data;
    t.ne[0]=d; t.ne[1]=n; t.ne[2]=h; t.ne[3]=b;
    t.nb[0]=unit;
    t.nb[1]=unit*d*(interleaved?h*3:1);
    t.nb[2]=unit*d*(interleaved?1:n);
    t.nb[3]=t.nb[1]*n*(interleaved?1:h);
    return t;
}

// Inputs already lie on the Q8_0 grid. Multiplying the original signed
// integers provides a reference independent of the packed VNNI layout.
static bool check_linear(int n, int k) {
    constexpr int m = 96;
    std::mt19937 rng(37);
    std::vector<uint8_t> encoded(m * k / 32 * 34);
    std::vector<float> weights(m*k), input(n*k), output(n*m, NAN);
    for (int j = 0; j < m*k/32; ++j) {
        float scale = (1 + j % 4) / 128.f;
        const auto half = ggml_fp32_to_fp16(scale);
        std::memcpy(encoded.data() + j*34, &half, 2);
        for (int i = 0; i < 32; ++i) {
            int q = int(rng() % 255) - 127;
            encoded[j*34 + 2+i] = uint8_t(q);
            weights[j*32 + i] = q * scale;
        }
    }
    for (int i = 0; i < n*k; ++i) {
        if (i/32 % 5 == 0) continue;
        input[i] = (i%32 ? int(rng()%255)-127 : 127) / 64.f;
    }
    auto w = tensor(encoded.data(), 34, k, m, 1, 1);
    w.nb[1] = k/32 * 34;
    w.nb[2] = w.nb[3] = m*w.nb[1];
    w.type = GGML_TYPE_Q8_0;
    if (!gsv_cpu::can_pack(&w)) return false;
    gsv_cpu::pack(&w);
    auto x = tensor(input.data(), 4, k, n, 1, 1);
    auto dst = tensor(output.data(), 4, m, n, 1, 1);
    dst.src[0] = &w;
    dst.src[1] = &x;
    for (int i = 0; i < 2; ++i) gsv_cpu::linear_op(&dst, i, 2, nullptr);
    for (int i = 0; i < n; ++i) for (int j = 0; j < m; ++j) {
        double ref = 0;
        for (int d = 0; d < k; ++d) ref += weights[j*k + d] * input[i*k + d];
        if (output[i*m + j] != ref) return false;
    }
    if (n == 190) {
        // Force thread and tile boundaries both inside and across a prefix.
        constexpr int S = 38, B = 5;
        int padding[B] = {37, 18, 0, 9, 1};
        const auto ref = output;
        x = tensor(input.data(), 4, k, S, B, 1);
        dst.ne[1] = S;
        dst.ne[2] = B;
        dst.nb[2] = m*S*sizeof(float);
        for (int threads : {1, 2, 5}) {
            std::fill(output.begin(), output.end(), NAN);
            for (int i = 0; i < threads; ++i) gsv_cpu::linear_op(&dst, i, threads, padding);
            for (int row = 0; row < n; ++row) for (int j = 0; j < m; ++j) {
                const int pos = row*m+j;
                if (output[pos] != (row%S < padding[row/S] ? 0.f : ref[pos])) return false;
            }
        }
    }
    return true;
}

static bool check(int S,int prompt,int threads,int H=4) {
    const int B=3, D=32;
    const int L = S+1, P=(L+15)&~15;
    std::mt19937 gen(S+prompt);
    std::normal_distribution<float> rand(0,0.84f);
    std::vector<float> qkv(D*3*H*L*B), out(D*H*S*B), got(D*H*B);
    for(auto & x:qkv) x=rand(gen);
    auto q=tensor(qkv.data(),4,D,L,H,B,true);
    auto k=tensor(qkv.data()+D*H,4,D,L,H,B,true);
    auto v=tensor(qkv.data()+D*H*2,4,D,L,H,B,true);
    q.ne[1]=k.ne[1]=v.ne[1]=S;
    std::vector<uint16_t> mask(S*S*B), dmask(L*B);
    auto skip=[&](int b){return b==0?0:b==1?(S-prompt-1)/2:S-prompt-1;};
    for(int b=0;b<B;++b) {
        for(int i=0;i<S;++i)for(int j=0;j<S;++j)
            mask[(b*S+i)*S+j]=(j<skip(b)||j>=std::max(i+1,S-prompt))?0xfc00:0;
        for(int i=0;i<L;++i) dmask[b*L+i]=i<skip(b)?0xfc00:0;
    }
    auto m=tensor(mask.data(),2,S,S,1,B);
    auto dst=tensor(out.data(),4,D,H,S,B);
    dst.src[0]=&q;dst.src[1]=&k;dst.src[2]=&v;dst.src[3]=&m;
    for(int i=0;i<threads;++i) gsv_cpu::prefill_attention(&dst,i,threads,nullptr);
    auto check_padding = [&](ggml_tensor result, auto fn, const std::vector<float> & reference) {
        if (S != 107 && S != 95 && S != 251) return true;
        std::vector<float> live(reference.size(), NAN);
        result.data = live.data();
        int padding[B] = {skip(0), skip(1), skip(2)};
        for (int i = 0; i < threads; ++i) fn(&result, i, threads, padding);
        for (int b = 0; b < B; ++b) for (int t = 0; t < S; ++t)
            for (int j = 0; j < H*D; ++j) {
                const int pos = (b*S+t)*H*D+j;
                if (live[pos] != (t < padding[b] ? 0.f : reference[pos])) return false;
            }
        return true;
    };
    if (!check_padding(dst, gsv_cpu::prefill_attention, out)) return false;
    std::vector<int32_t> key(10*P*H*B),val(8*P*H*B);
    auto kc=tensor(key.data(),4,10,P,H,B),vc=tensor(val.data(),4,8,P,H,B);
    float tmp=0.f;
    auto cache=tensor(&tmp,4,1,1,1,1);
    cache.src[0]=&k;cache.src[1]=&v;cache.src[2]=&kc;cache.src[3]=&vc;
    for(int i=0;i<threads;++i) gsv_cpu::prefill_kv(&cache,i,threads,nullptr);
    double fused_err = 0;
    std::vector<float> fused;
#ifdef GSV_AR_FAST_KV
    if (gsv_cpu::prefill_bf16_available()) {
        fused.resize(out.size());
        std::vector<int32_t> k2(key.size()), v2(val.size());
        auto key2=tensor(k2.data(),4,10,P,H,B), val2=tensor(v2.data(),4,8,P,H,B);
        auto result=dst;
        result.data=fused.data();
        result.src[4]=&key2;
        result.src[5]=&val2;
        for(int i=0;i<threads;++i) gsv_cpu::prefill_q8(&result,i,threads,nullptr);
        if (!check_padding(result, gsv_cpu::prefill_q8, fused)) return false;
        if (key != k2 || val != v2) {
            std::fprintf(stderr, "fused prefill wrote incorrect keys or values at S=%d\n", S);
            return false;
        }
    }
#endif
    for(auto * t:{&q,&k,&v}) {t->data=(char*)t->data+t->nb[1]*S;t->ne[1]=1;}
    auto dm=tensor(dmask.data(),2,L,1,1,B);
    auto dec=tensor(got.data(),4,D,H,1,B);
    dec.src[0]=&q;dec.src[1]=&k;dec.src[2]=&v;dec.src[3]=&kc;dec.src[4]=&vc;dec.src[5]=&dm;
    for(int i=0;i<threads;++i)gsv_cpu::decode_q8(&dec,i,threads,nullptr);
    if (H >= 8) {
        // Alignment probes must work both before and after row compaction.
        auto reference = got;
        gsv_ar_alignment::sample peaks[B];
        for (auto & sample : peaks) sample.fill(-1000);
        gsv_cpu::decode_rows plain = {nullptr, peaks, 3, S-prompt, 0};
        for(int i=0;i<threads;++i)gsv_cpu::decode_q8(&dec,i,threads,&plain);
        for (const auto & sample : peaks) if (sample[0] == -1000 || sample[1] != -1000) return false;
        if (reference != got) return false;
    }
    auto row=[&](int b,int i,int h,int type){return &qkv[(((b*L+i)*3+type)*H+h)*D];};
    // Drop the middle sequence and reorder the survivors. The cache stays
    // where it was allocated, even when the working rows are compacted.
    int rows[] = {2,0};
    std::vector<float> work(2*3*H*D), reduced(2*H*D);
    std::vector<uint16_t> partial(2*L);
    for (int i=0; i<2; ++i) {
        std::copy_n(row(rows[i],S,0,0), 3*H*D, work.data()+i*3*H*D);
        std::copy_n(dmask.data()+rows[i]*L, L, partial.data()+i*L);
    }
    auto rq=tensor(work.data(),4,D,1,H,2,true);
    auto rk=tensor(work.data()+H*D,4,D,1,H,2,true);
    auto rv=tensor(work.data()+2*H*D,4,D,1,H,2,true);
    auto rm=tensor(partial.data(),2,L,1,1,2);
    auto rd=tensor(reduced.data(),4,D,H,1,2);
    rd.src[0]=&rq; rd.src[1]=&rk; rd.src[2]=&rv;
    rd.src[3]=&kc; rd.src[4]=&vc; rd.src[5]=&rm;
    gsv_cpu::decode_rows batch = {rows, nullptr, 0, 0, 0};
    for(int i=0;i<threads;++i)gsv_cpu::decode_q8(&rd,i,threads,&batch);
    for (int i=0; i<2; ++i) {
        if (!std::equal(reduced.begin()+i*H*D, reduced.begin()+(i+1)*H*D, got.begin()+rows[i]*H*D)) {
            std::fprintf(stderr, "incorrect KV cache slot for S=%d row %d\n", S, rows[i]);
            return false;
        }
    }
    std::vector<uint16_t> fk(D*L*H*B), fv(D*L*H*B);
    std::vector<float> fpout(B*H*D);
    for (int b = 0; b < B; ++b) for (int h = 0; h < H; ++h) for (int i = 0; i < L; ++i) {
        int at = ((b*H + h)*L + i) * D;
        ggml_fp32_to_fp16_row(row(b, i, h, 1), fk.data() + at, D);
        ggml_fp32_to_fp16_row(row(b, i, h, 2), fv.data() + at, D);
    }
    auto key16 = tensor(fk.data(), 2, D, L, H, B);
    auto value16 = tensor(fv.data(), 2, D, L, H, B);
    auto dec16 = tensor(fpout.data(), 4, D, H, 1, B);
    dec16.src[0] = &q;
    dec16.src[1] = &key16;
    dec16.src[2] = &value16;
    dec16.src[3] = &dm;
    for (int i = 0; i < threads; ++i) gsv_cpu::decode_attention(&dec16, i, threads, nullptr);
    double error16 = 0;
    double err[2]={}, power[2]={};
    for(int b=0;b<B;++b)for(int h=0;h<H;++h)for(int i=0;i<L;++i) {
        if(S>260 && i>4 && i<S-3 && i!=S-prompt && i!=S-prompt-1)continue;
        float * x=row(b,i,h,0);
        const int to=std::max(i+1,S-prompt);
        double total=0.,ref[D]={};
        for(int j=skip(b);j<to;++j) {
            double dot=0.;
            const float * key=row(b,j,h,1),*value=row(b,j,h,2);
            for(int d=0;d<D;++d) dot+=double(x[d])*key[d];
            double p=std::exp(dot/std::sqrt(double(D)));
            total+=p;
            for(int d=0;d<D;++d) ref[d]+=p*value[d];
        }
        const int end=i==S;
        float * y=end?&got[(b*H+h)*D]:&out[((b*S+i)*H+h)*D];
        for(int d=0;d<D;++d) {
            double gt=ref[d]/total;
            power[end]+=gt*gt;
            err[end]+=(y[d]-gt)*(y[d]-gt);
            if (end) {
                double delta = fpout[(b*H+h)*D + d] - gt;
                error16 += delta * delta;
            } else if (!fused.empty()) {
                double delta = fused[y-out.data()+d] - gt;
                fused_err += delta * delta;
            }
        }
    }
    double pre=std::sqrt(err[0]/power[0]),decode=std::sqrt(err[1]/power[1]);
    double fp16 = std::sqrt(error16 / power[1]);
    double fused_rel=std::sqrt(fused_err/power[0]);
    printf("S=%d prompt=%d threads=%d prefill=%g fused=%g decode8=%g decode16=%g\n",
           S,prompt,threads,pre,fused_rel,decode,fp16);
    return pre<2e-6 && fused_rel<0.022 && decode<0.022 && fp16<0.001;
}
#endif
int main(){
#ifdef GSV_AR_AVX
    if(!gsv_cpu::supported())return 77;
    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 14, 15, 16, 17, 190}) {
        if (!check_linear(n, 96) || !check_linear(n, 2048)) {
            std::fprintf(stderr, "incorrect packed matrix product for %d columns\n", n);
            return 1;
        }
    }
    bool ok=true;
    ok &= check(107,0,5,8);
    ok &= check(95,94,3);
    for(int n:{1,2,7,15,16,17,31,32,33,63,64,65,112,251,447,931,2048,4095})
        for(int th:{1,2}) ok &= check(n,n/3,th);
    return ok?0:1;
#else
    return 77;
#endif
}
