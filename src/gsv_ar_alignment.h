#pragma once
#include <algorithm>
#include <array>
#include <vector>

// Optional CPU narration diagnostic. Positions are relative to the start of
// the target text, without left padding or reference phones. One sample per
// four generated tokens, with -1 for an uncertain or non-text peak.
class gsv_ar_alignment {
    std::vector<int> path;
    int valid = 0;

public:
    using sample = std::array<int, 6>;

    void observe(sample peaks) {
        std::sort(peaks.begin(), peaks.end());
        auto begin = std::lower_bound(peaks.begin(), peaks.end(), 0);
        auto end = peaks.end();
        if (end - begin >= 3) {
            const int x = begin[(end - begin) / 2];
            if (std::count_if(begin, end, [x](int p) { return p >= x-3 && p <= x+3; }) >= 3) {
                path.push_back(x);
                ++valid;
                return;
            }
        }
        path.push_back(-1);
    }

    // Estimate only substantial, sustained skips. Unreliable alignment
    // supplies no evidence for a retry. This is not a transcript verifier.
    int skipped(int phones) const {
        const int n = (int) path.size();
        if (phones < 24 || n < 8 || valid * 5 < n * 3) return 0;
        int gap = 0;
        // The first step can still refer to the end of the prompt.
        const int start = *std::min_element(path.begin()+1, path.begin()+4);
        if (start >= 7) gap = start;
        const int last = *std::max_element(path.end()-8, path.end());
        if (last >= 0 && phones - last >= 7) gap = std::max(gap, phones - last);
        for (int i = 2; i+2 < n; ++i) {
            if (path[i-2] < 0 || path[i-1] < 0) continue;
            // Require support on both sides. A single head or a one-frame
            // excursion followed by a return must not count as a skipped word.
            const int before = std::max(path[i-2], path[i-1]);
            const int after = std::min({path[i], path[i+1], path[i+2]});
            if (after - before >= 8) gap = std::max(gap, after - before - 2);
        }
        return gap;
    }
};
