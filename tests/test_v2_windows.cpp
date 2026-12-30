// Usage: test_v2_windows <s2.gguf> <frames> [more lengths...]. The default
// checks FP32. Set GSV_V2_CPU=1 and GSV_V2_FILTERS to exercise a CPU profile.
#include "gsv_v2sovits.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    std::vector<int> lengths;
    for (int i=2; i<argc; ++i) {
        int t = std::atoi(argv[i]);
        if (t < 1 || t > 4096) return 2;
        lengths.push_back(t);
    }
    gsv_v2sovits_cfg cfg;
    cfg.n_threads = 2;
    std::mt19937 gen(9135);
    std::normal_distribution<float> rand(0,.35f);
    std::vector<float> z(192 * *std::max_element(lengths.begin(),lengths.end())), ge;
    std::vector<std::vector<float>> ref(lengths.size());
    for (auto & v : z) v = rand(gen);
    setenv("GSV_TIME_CONV","1",1);
    for (int tiled=0; tiled<=1; ++tiled) {
        setenv("GSV_LOW_RAM",tiled ? "1" : "0",1);
        std::unique_ptr<gsv_v2sovits> dec(gsv_v2sovits::load(argv[1],cfg));
        if (!dec) return 1;
        if (!tiled) {
            ge.resize(dec->gin_channels());
            for (auto & v : ge) v = rand(gen);
        }
        std::vector<float> wav;
        if (dec->decode_wav(z.data(),0,ge.data(),wav) || dec->flow_reverse(z.data(),0,ge.data(),wav)) return 3;
        dec->decode_codes(nullptr,-1,wav);
        if (!wav.empty()) return 3;
        for (size_t j=0; j<lengths.size(); ++j) {
            const int T = lengths[j];
            if (!dec->decode_wav(z.data(),T,ge.data(),wav) || wav.size()!=size_t(T)*dec->upsample()) return 4;
            double enc_ms, flow_ms, dec_ms;
            dec->last_stage_ms(enc_ms,flow_ms,dec_ms);
            if (!(dec_ms > 0) || !std::isfinite(dec_ms)) return 4;
            auto & full=ref[j];
            if (!tiled) {
                full.swap(wav);
                continue;
            }
            if (wav.size()!=full.size()) return 4;
            double noise=0, signal=0, peak=0;
            for (size_t i=0; i<full.size(); ++i) {
                double d=double(full[i])-wav[i];
                noise+=d*d;
                signal+=double(full[i])*full[i];
                peak=std::max(peak,std::abs(d));
            }
            printf("T=%d n=%zu peak=%g rel=%g dec_ms=%.2f\n",T,full.size(),peak,std::sqrt(noise/signal),dec_ms);
            if (T <= 512 && full != wav) return 5;
            if (!(signal>0 && noise<signal*1e-8 && peak<1e-4)) return 1;
        }
    }
    return 0;
}
