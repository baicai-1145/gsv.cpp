#include "gsv_v2_cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#ifdef GSV_V2_AVX512
// Flow uses [384,192,5] cross-correlation. Include incomplete tiles, the
// six-tile scratch boundary and bias at both edges of a zero-padded input.
static bool check_flow(int T, int threads) {
    constexpr int C = 192;
    std::mt19937 gen(T + 256 * threads);
    std::normal_distribution<float> rnd;
    std::vector<float> x(C*T), w(2*C*C*5), bias(2*C), y(2*C*T, NAN);
    for (auto & v : x) v = rnd(gen);
    for (auto & v : w) v = .035f * rnd(gen);
    for (auto & v : bias) v = .1f * rnd(gen);
    for (int ith = threads-1; ith >= 0; --ith) {
        gsv_v2_cpu::flow_in(x.data(), w.data(), bias.data(), y.data(), T, ith, threads);
    }
    for (float v : y) if (!std::isfinite(v)) return false;
    double power = 0, error = 0, peak = 0;
    for (int o = 0; o < 2*C; ++o) {
        if (T > 128 && o % 37 != 0 && o != 2*C-1) continue;
        for (int t = 0; t < T; ++t) {
            double ref = bias[o];
            for (int c = 0; c < C; ++c) for (int k = 0; k < 5; ++k) {
                const int i = t+k-2;
                if (i >= 0 && i < T) ref += double(x[c*T+i]) * w[(o*C+c)*5+k];
            }
            const double d = ref - y[o*T+t];
            power += ref*ref;
            error += d*d;
            peak = std::max(peak, std::abs(d));
        }
    }
    const double rms = std::sqrt(error/power);
    if (rms < 8.e-6 && peak < 4.e-5) return true;
    std::fprintf(stderr, "flow T=%d nth=%d relative RMS %.5g peak %.5g\n", T,threads,rms,peak);
    return false;
}

// Non-multiple-of-16 lengths and slab boundaries exercise both masked
// accesses and halos. Use disjoint task orders to catch partition errors.
static bool check(int T, int C, int threads) {
    std::mt19937 gen(T * 373 + C);
    std::uniform_real_distribution<float> rnd(-1, 1);
    std::vector<float> x(2*C*T), cond(2*C), w(7*C), gate(C*T, NAN), pcm(T, NAN);
    for (float & v : x) v = 7.f * rnd(gen);
    for (float & v : cond) v = 3.f * rnd(gen);
    for (float & v : w) v = .05f * rnd(gen);
    x[0] = -1.e3f;
    x[C*T] = 1.e3f;
    const float bias = .013f;
    for (int ith = threads-1; ith >= 0; --ith) {
        gsv_v2_cpu::gate(x.data(), cond.data(), gate.data(), T, C, ith, threads);
        gsv_v2_cpu::post(x.data(), w.data(), bias, pcm.data(), T, C, ith, threads);
    }
    for (int i = 0; i < C*T; ++i) {
        const float a = x[i]+cond[i/T], b = x[C*T+i]+cond[C+i/T];
        const double ref = std::tanh(double(a)) / (1. + std::exp(-double(b)));
        if (!(std::abs(gate[i]-ref) < 4.e-7)) {
            std::fprintf(stderr, "gate T=%d C=%d i=%d got %.9g expected %.9g\n", T,C,i,gate[i],ref);
            return false;
        }
    }
    for (int t = 0; t < T; ++t) {
        double sum = bias;
        for (int c = 0; c < C; ++c) for (int k = 0; k < 7; ++k) {
            const int i = t + k - 3;
            if (i < 0 || i >= T) continue;
            const float v = x[c*T+i]*(1.f/3.f);
            sum += double(v < 0 ? v*.01f : v)*w[c*7+k];
        }
        if (!(std::abs(pcm[t]-std::tanh(sum)) < 1.5e-6)) {
            std::fprintf(stderr, "post T=%d C=%d t=%d got %.9g expected %.9g\n", T,C,t,pcm[t],std::tanh(sum));
            return false;
        }
    }
    return true;
}
#endif

int main() {
#ifdef GSV_V2_AVX512
    if (!gsv_v2_cpu::available()) return 77;
    for (int n : {1, 2, 5}) for (int c : {16, 24}) {
        for (int t : {1, 3, 7, 15, 16, 17, 45, 65, 510, 1023, 1024, 1031, 2048, 4097, 13127}) {
            if (!check(t, c, n)) return 1;
        }
    }
    for (int t : {1, 7, 127, 128, 129, 638, 768, 769, 1715}) {
        if (!check_flow(t, 1 + t % 5)) return 1;
    }
    std::puts("flow convolution, gate and waveform convolution passed");
    return 0;
#else
    return 77;
#endif
}
