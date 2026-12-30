#include "../tools/narrate_duration.h"
#include "../src/gsv_ar_alignment.h"
#include <cstdio>

static int alignment(int first, int last, int skip, bool unreliable = false) {
    gsv_ar_alignment track;
    for (int i = first; i < last; i += 2) {
        if (i >= 44 && i < 44 + skip) continue;
        // Known text positions in a left-padded batch. Two outlying heads
        // and a single noisy frame must not force a resample.
        int x = i == 32 ? 81 : i;
        gsv_ar_alignment::sample s = {x, x+1, x, x+2, 90, -1};
        if (unreliable && i % 4 == 0) s.fill(-1);
        track.observe(s);
    }
    return track.skipped(128);
}

int main() {
    narration_duration timing;
    if (timing.short_segment(8, 8) || timing.short_segment(80, 160)) return 1;
    if (!timing.short_segment(120, 118)) return 2;
    for (int i = 0; i < 10; ++i) timing.observe(100, 275 + i);
    // A slow outlier should not move the threshold far enough to affect normal speech.
    timing.observe(55, 640);
    if (!timing.short_segment(122, 113) || timing.short_segment(132, 290)) return 3;
    if (timing.short_segment(22, 30) || !timing.short_segment(100, 160)) return 4;
    // A genuinely faster reader is evaluated at its own pace.
    for (int i = 0; i < 40; ++i) timing.observe(100, 190);
    if (timing.short_segment(100, 160) || !timing.short_segment(100, 120)) return 5;
    if (alignment(0, 128, 0) != 0 || alignment(0, 126, 0) != 0) return 6;
    if (alignment(0, 92, 0) < 32 || alignment(10, 128, 0) < 8) return 7;
    if (alignment(0, 128, 14) < 10 || alignment(0, 128, 4)) return 8;
    if (alignment(10, 92, 14, true)) return 9;
    if (gsv_ar_alignment().skipped(128)) return 10;
    std::puts("narration duration checks passed");
}
