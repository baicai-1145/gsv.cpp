#include "gsv_sampler.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

int main() {
    // This seed produces a zero in the first uniform draw. Exponential
    // noise is used as a divisor and must still be positive.
    gsv_rng zero(41130263);
    if (!(zero.exponential() > 0.f)) {
        std::fprintf(stderr, "non-positive exponential sample\n");
        return 3;
    }

    // All occurrences of a token gather the same unmodified logit.
    const int32_t history[] = {2, -1, 0, 0, 9, 2, 0};
    gsv_sampler_cfg cfg;
    float untouched = 3;
    for (int n : {0, -1}) gsv_logits_to_probs(cfg, &untouched, n, history, 7, &untouched);
    if (untouched != 3) return 4;
    cfg.top_k = 0;
    cfg.repetition_penalty = 2;
    float logits[] = {4, 1, -2, 0};
    float probs[4];
    gsv_logits_to_probs(cfg, logits, 4, history, 7, probs);
    if (logits[0] != 2 || logits[1] != 1 || logits[2] != -4 || logits[3] != 0) {
        std::fprintf(stderr, "repeated history produced logits %g, %g, %g, %g\n",
                     logits[0], logits[1], logits[2], logits[3]);
        return 1;
    }
    const float z = 1 + std::exp(-1.f) + std::exp(-6.f) + std::exp(-2.f);
    if (!(std::abs(probs[0] - 1/z) < 1e-6f && std::abs(probs[2] - std::exp(-6.f)/z) < 1e-6f)) return 2;

    // At a top-k tie, both equal candidates survive. The output may alias
    // the consumed logits, even when the penalty needs the original row.
    cfg.top_k = 1;
    float row[] = {2, 1, -3, 0};
    gsv_logits_to_probs(cfg, row, 4, history, 7, row);
    if (row[0] != .5f || row[1] != .5f || row[2] || row[3]) return 4;

    // Top-k zeroes most probabilities. The sparse sampler must consume
    // the same draws as the full exponential race, including at the tail.
    std::vector<float> p(1025), draws(p.size());
    p[21] = .35f;
    p[97] = .55f;
    p[1024] = .10f;
    gsv_rng full(12345), sparse(12345);
    for (int step=0; step<500; ++step) {
        const int expected = gsv_sample(p.data(), (int)p.size(), full, draws.data());
        const int got = gsv_sample(p.data(), (int)p.size(), sparse, nullptr);
        if (got != expected || p[got] == 0.f || full.s != sparse.s) return 5;
    }
    return 0;
}
