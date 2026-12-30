#include "gsv_ar.h"
// Run with a real v2 AR GGUF. A short sequence can reach EOS before its peer.
#include <cstdio>
#include <memory>
#include <vector>

int main(int argc,char **argv){
    if(argc!=2)return 2;
    gsv_ar_cfg cfg;
    cfg.n_threads=2;
    std::unique_ptr<gsv_ar> model(gsv_ar::load(argv[1],cfg));
    if(!model)return 2;
    gsv_ar_request s,l;
    for(int j=0;j<93;++j)s.prompt.push_back((j*81+17)%1024);
    for(int j=0;j<48;++j)s.phones.push_back(j%3==2?5:160+j%39);
    l=s;
    for(int j=0;j<132;++j)l.phones.push_back(j%3==2?5:170+j%55);
    s.bert.resize(1024*s.phones.size());
    l.bert.resize(1024*l.phones.size());
    const std::vector<uint64_t> seeds(2,12345);
    constexpr int cutoff=130;
    bool ok=true;
    auto invalid = l;
    invalid.prompt.pop_back();
    if (!model->generate({s, invalid}, gsv_sampler_cfg(), 12345, 5, 6).tokens.empty()) return 4;
    invalid = l;
    invalid.bert.pop_back();
    if (!model->generate({s, invalid}, gsv_sampler_cfg(), 12345, 5, 6).tokens.empty()) return 5;
    for (auto rows:{std::vector<gsv_ar_request>{s,l},std::vector<gsv_ar_request>{l,s}}) {
        auto r=model->generate(rows,gsv_sampler_cfg(),12345,cutoff,cutoff+7,nullptr,&seeds);
        if (r.tokens.size()!=2 || r.lens.size()!=2)return 3;
        auto tracked=model->generate(rows,gsv_sampler_cfg(),12345,cutoff,cutoff+7,nullptr,&seeds,12);
        if (tracked.tokens!=r.tokens || tracked.lens!=r.lens ||
            tracked.skipped_phones.size()!=2 || !r.skipped_phones.empty()) return 6;
        for(int i=0;i<2;++i){
            int n=(int)r.tokens[i].size()-(int)s.prompt.size();
            printf("phones=%zu lens=%d actual=%d max=%d\n",rows[i].phones.size(),r.lens[i],n,cutoff);
            ok &= (n<=cutoff && n==r.lens[i]);
        }
    }
    return ok?0:1;
}
