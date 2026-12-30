#pragma once
#include <algorithm>
#include <array>
#include <cstddef>

// Long Chinese paragraphs can contain several sentences. EOS after only the
// first sentence is legal for the GPT sampler, but usually cuts narration off.
// Estimate the pace from recent long segments without retaining any audio.
class narration_duration {
    std::array<double, 21> ratios{};
    std::size_t seen = 0;

public:
    bool short_segment(std::size_t phones, std::size_t tokens) const {
        if (phones < 48) return false;
        double minimum = 1.5;
        if (seen >= 5) {
            auto copy = ratios;
            const auto n = std::min(seen, copy.size());
            std::nth_element(copy.begin(), copy.begin()+n/2, copy.begin()+n);
            minimum = 0.65 * copy[n/2];
        }
        return tokens < phones * minimum;
    }
    void observe(std::size_t phones, std::size_t tokens) {
        if (phones >= 48 && tokens) ratios[seen++ % ratios.size()] = double(tokens) / phones;
    }
};
