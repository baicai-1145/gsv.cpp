# bf16 direct-conv kernel for the dec stage (ggml-cpu patch)

The kernel that makes the vocoder 1.68× faster lives in the vendored `llama.cpp`, which is **not**
version-controlled here. This directory holds the export so it survives a rebuild of that tree.

## Files

| file | what it is |
|---|---|
| `ops_conv_bf16.cpp` | the kernel, new file → `llama.cpp/ggml/src/ggml-cpu/` |
| `ops-cpu.patch` | diff of `ops.cpp`, `ops.h`, `CMakeLists.txt` (call site, struct decl, source list entry) |

## Why a separate translation unit

`vdpbf16ps` needs AVX512BF16. Building all of ggml-cpu with AVX-512 makes the AR decode **2.2× slower**,
and the dec stage is only ~57% of the pipeline — so that trade is a net loss. The kernel gets its ISA
from a `#pragma GCC target("avx512f,avx512vl,avx512bf16,f16c,fma")` region around one function, and
`gsv_conv_bf16_available()` gates it on `__builtin_cpu_supports("avx512bf16")` at runtime. Everything
else stays AVX2.

## How it gets triggered

`ggml_compute_forward_conv_direct_1d` takes the bf16 path when `src[0]->type == GGML_TYPE_BF16`. Nothing
in the model loader produced bf16 weights, so the kernel was unreachable until `GSV_BF16_CONV=1` was
added to `gsv_vocoder_ggml.cpp` (that part lives in the main repo): it converts 3D `.weight` tensors
f32→bf16 **in place** (bf16 is half the bytes, so the f32 buffer already allocated holds it and the read
pointer never overtakes the write pointer), and fixes `nb[0..3]`. Biases and norm weights stay f32.

The graph planner already sized the workspace for the bf16 path
(`ggml/src/ggml-cpu/ggml-cpu.c`, `case GGML_OP_CONV_DIRECT_1D`), so no change was needed there.

## Measured

4.12 s dec fixture, threads=2, one binary. `perf stat` on an idle host (`load 0.01`), 3 runs each.
Cycles are the metric that matters here — this VM's wall clock varies up to 11x between runs of the
same command (shared VM, `load average` peaked at 31), so treat any single wall-clock reading as noise.

| weights | cycles | instructions | dec | wav cos |
|---|---|---|---|---|
| f32 | 18.14 G | 30.80 G | 2588 ms | 0.999917 |
| bf16, first working version | 10.97 G | 14.58 G | 1539 ms | 0.999792 |
| bf16, 32-oc + prefetch | 10.10 G | 14.13 G | 1373 ms | 0.999791 |
| **bf16, + vector epilogue** | **9.50 G** | 12.89 G | **1282 ms** | 0.999791 |

1.98x wall / 1.91x cycles against f32. IPC falls from 1.70 (f32) to 1.33 (bf16): the kernel issues
fewer, heavier instructions (32 MAC each) and becomes more load-bound, which is why the win is not 2x.

## The dec-epi branch is broken and stays out

`agent/nzq20e/dec-epi` (b6e2890) vectorises ggml'''s own `conv_direct_1d` epilogue and reports
1585 -> 1463 ms, 62% -> 67.2% of peak, with a per-stage table that explains the structural cap well:
the epilogue only dominates on the IC<=32 tail shapes, which are 16% of the MAC (stage3 8.5 + stage4
4.25 of 80.75 GMAC), so it cannot reach a 10% end-to-end move.

**It must not be merged as it stands.** b6e2890 dropped `tanhf` from the scalar fallback it keeps for
`slope < 0` activations. `conv_post` is called with `leaky_slope = -1.0`, meaning tanh, so the
waveform came out half-wave rectified: wav cos 0.999917 -> 0.140021 with the FFT peak at DC. The fix
(33f55e2) only ever existed in the agent worktree, and `git log -- patches/0002` shows the file was
never touched on the branch after b6e2890, so a merge resurrects the broken revision. That is what
`7cadb36` reverted after a fresh clone + apply + build on a second machine reproduced cos=0.140021.

The reason this survived a local check is worth keeping: the bench compared V_new against V_old, and
V_old had been simplified the same way, so it contained no `tanhf` either - no row could exercise
slope<0. Two wrong copies agreeing. The fix has to come from the worktree patch (33f55e2), and any
re-landing needs a tanh-specific parity row, not just a wav cos.

## The verify box has to be rebuilt, and how

`~/gsv/llama.cpp` is a hand-maintained dirty tree (ggml.h, ggml-cpu.c, ops.h, CMakeLists.txt and
ops.cpp all modified, only part of it in git). During the dec-epi merge check I ran
`git checkout -- ggml/src/ggml-cpu/ops.cpp` to get a clean base for `patch`, which discarded the
uncommitted im2col_fast path that only existed on that machine. Git cannot recover it - no ref and no
stash contains it, and `patches/ops-cpu.patch` is the only copy.

Assembling it back by extracting function bodies out of the patch does not work: the patch adds
`ggml_compute_forward_im2col_f32_1d`, `..._f16_1d`, `..._fast_1d` and helpers such as
`ggml_im2col_1d_valid_start/_end` in one go, so each extraction round just surfaces the next missing
symbol. The patch also does not apply to a plain master checkout (3/3 hunks rejected), which means it
expects an earlier patch in the stack.

Correct recovery, in order:
  cd ~/gsv && git clone <pinned llama.cpp revision> llama2 && cd llama2
  git apply --3way /path/to/gsv.cpp/patches/<earlier stack patches, in order>
  git apply --3way /path/to/gsv.cpp/patches/ops-cpu.patch
  cp /path/to/gsv.cpp/patches/ops_conv_bf16.cpp ggml/src/ggml-cpu/   # if the bf16 path is wanted
  cmake -B build-avx2 -DGGML_NATIVE=OFF -DGGML_AVX512=ON && cmake --build build-avx2 -j
Then confirm with `nm -D bin/libggml-cpu.so.0 | grep im2col_fast` before running anything - that is
the check that would have caught this immediately instead of three failed builds.

The lesson is the one this file keeps recording: never `git checkout`/reset a tree you did not create
without dumping its diff first. A scratch build host is not disposable if the code you need was never
committed.

### int8 (VNNI) works, and does not pay

A full int8 kernel was written and debugged until it was numerically correct: u8 activations with a
per-8t-tile scale, s8 weights with a per-oc scale, `vpdpbusd` with oc in the lanes and one broadcast
feeding two instructions, zero point folded out of the int32 accumulator. It reproduces `cos=0.990`
end to end. Same binary, same flags, one env var apart:

```
                cycles      wall        cos
th=2 int8      10.33 G    1381.4 ms   0.990023
th=2 bf16      10.23 G    1381.3 ms   0.999789
th=1 int8       6.42 G    1652.6 ms   0.990023
th=1 bf16       5.94 G    1559.1 ms   0.999792
```

int8 halves the MAC instructions (1.27 G against 2.53 G) and still takes more cycles, so it is
nowhere near its own issue roofline. Three things eat the 3.0x instruction advantage: an extra pass
over the activations to compute the per-tile scale, a heavier pack (two-level `unpack_epi8/epi16`
against one `unpack_epi16`), and a heavier epilogue (`cvtepi32*2, sub, mul, mul, add` per oc row
against a single `add`). Quantisation quality also costs more than a per-layer estimate predicts:
an isolated test said 0.996 for the chain, the real thing gives 0.990.

Two bugs were found on the way, both worth remembering: the epilogue had a generator f-string
`c{j}_0` evaluated at generation time, so every t row stored the same accumulator; and the zero-point
correction was `(acc - 128*xs*sum_q) * (xs*ws)` instead of `(acc - 128*sum_q) * (xs*ws)`, which is
300x off and showed up as an all-zero waveform rather than as noise.

### int8 (VNNI) works, and does not pay

A full int8 kernel was written and debugged until it was numerically correct: u8 activations with a
per-8t-tile scale, s8 weights with a per-oc scale, `vpdpbusd` with oc in the lanes and one broadcast
feeding two instructions, zero point folded out of the int32 accumulator. It reproduces `cos=0.990`
end to end. Same binary, same flags, one env var apart:

```
                cycles      wall        cos
th=2 int8      10.33 G    1381.4 ms   0.990023
th=2 bf16      10.23 G    1381.3 ms   0.999789
th=1 int8       6.42 G    1652.6 ms   0.990023
th=1 bf16       5.94 G    1559.1 ms   0.999792
```

int8 halves the MAC instructions (1.27 G against 2.53 G) and still takes more cycles, so it is
nowhere near its own issue roofline. Three things eat the 3.0x instruction advantage: an extra pass
over the activations to compute the per-tile scale, a heavier pack (two-level `unpack_epi8/epi16`
against one `unpack_epi16`), and a heavier epilogue (`cvtepi32`, `sub`, two `mul`, `add` per oc row
against a single `add`). Quantisation quality also costs more than a per-layer estimate predicts: an
isolated test said 0.996 for the chain, the real thing gives 0.990.

Two bugs were found on the way, both worth remembering: the generated epilogue contained an `f`-string
`c{j}_0` that was evaluated at generation time, so every t row stored the same accumulator; and the
zero-point correction was `(acc - 128*xs*sum_q) * (xs*ws)` instead of `(acc - 128*sum_q) * (xs*ws)`,
which is off by 1/xs and showed up as an all-zero waveform rather than as noise.

### The host has ONE physical core - every roofline number here was wrong once

`/proc/cpuinfo` reports `cpu cores: 1`, `siblings: 2`, both processors on `core id 0`: two SMT
threads on a single core. Measured:

```
threads=1  5.36 G cycles  IPC 2.39  1366 ms
threads=2  9.57 G cycles  IPC 1.35  1280 ms     <- 2x the threads buys 6.7%
```

So the second thread costs 4.2 G cycles and returns 86 ms: it steals issue slots from its sibling.
Earlier notes in this file assumed 2 cores, 262 GMAC/s peak and a 4.4x gap to the roofline measured
at 22% of peak. The corrected numbers are one core, 131.3 GMAC/s, and **81 GMAC in 1.28 s = 63
GMAC/s = 48% of peak, i.e. 2.1x of headroom**. Single-threaded IPC is 2.39, which is healthy for
this loop - the low IPC seen in the 2-thread profiles was sibling contention, not bad codegen.

This matters for how the negative results are read: the changes that tried to buy ILP (lane layout,
unrolling, pointer walks) were chased against a latency story that a contended SMT core made
unmeasurable. Any further kernel work should be measured with `--threads 1` first.

### Is the im2col DRAM traffic the cost? No.

`im2col` is 15.8% of the dec stage and writes `KPP x OLp` dwords per layer (371 MB for the largest
one), which made "fuse it into a t-tile so it stays in L1/L2" look like the big remaining win. It is
not. Pinning every kp2 row to the same buffer keeps the read volume and the conversion work identical
while removing the write stream entirely:

```
GSV_PACK_TINY=0   9.49 G cycles   1275.7 ms
GSV_PACK_TINY=1   9.22 G cycles   1241.0 ms      -> 2.8%
```

So only ~0.28 G of that phase's ~1.5 G cycles is DRAM write traffic; the rest is reading the
activations K times, applying `xform`, converting to bf16 and pairing them. Fusing changes where the
bytes land, not how many conversions happen, which caps the whole idea at 3% - and the earlier fused
attempt paid more than that in lost prefetching (+16%).

### Channel-width histogram (`GSV_DEC_T=1`)

```
[oc-hist] <=16:0.0% <=32:10.6% <=64:22.5% <=128:42.0% <=256:21.1% >256:3.8%
```

Every OC in this model is a multiple of 32, and no layer below 17 contributes FMA, so `OCp =
round16(OC)` is always an exact multiple of the 32-wide oc block and the kernel wastes nothing on
padding. This closes the "pick NOB per layer" idea: there is no small-OC layer to rescue.

It also explains the NOB=3 experiment (+16%): with a 48-wide step, an OC=64 layer runs two passes
where the second one covers oc 48..95 and is entirely discarded, and an OC=32 layer computes 48 for
32 useful columns. Weighted by the histogram that is ~15% extra work, which is exactly what was
measured. **NOB must divide OCp; 2 is the right value for these channel counts.**

### Where the time goes (`GSV_DEC_T=1`)

```
pack = 1.0%   im2col = 15.2%   kernel = 83.8%
fma/layer = 10.21 M   kernel_eff = 100.5%
```

`kernel_eff` is `dpbf16ps count * 2 cycles` over the measured kernel time, so **100.5% means the
vdpbf16ps issue port is saturated**. The micro-kernel is done; three further attempts to speed it up
are recorded below because each one looked plausible and none worked.

The pack is 1.0% — phase 1a repacks the weights on every call, which is not worth caching.

## What was tried on the kernel and rejected

| attempt | result |
|---|---|
| 32 oc per pass (12 broadcasts feed 24 dpbf16ps instead of 12) | **kept** — put 60% of the samples on `vpbroadcastd` down to 18%, 10.97 → 10.9 G cycles |
| software prefetch of the next Xb row, distance 4 | **kept** — 10.9 → 10.47 G cycles; a predicted branch with 4 prefetches per iteration beat the L2 latency it was hiding |
| tap/oc sweep: (taps, oc-blocks) = (8,2) (8,3) (6,4) (16,1) (12,2) | (8,2) won by 1.4%; (6,3) and (8,2) at 6/8 taps cost 16.5 G — register spills |
| unroll the kp2 loop x2 | 1524 ms, slower — the loop control was not the limiter, the samples on `add` were stalls |
| lanes = t instead of oc (contiguous 512-bit activation loads, vector epilogue) | 10.85 G / 1515 ms — 19% fewer *instructions* but IPC fell 1.24 → 1.00, a wash |
| fuse the im2col into the t-tile loop so the tile stays in L1 | 1608 ms, 16% worse — per-tile packing turns the activation reads into strided gathers and the hardware prefetcher stops working; the whole-row pack streams better |
| **vectorise the epilogue**: 8x8 register transpose + one 256-bit masked store per oc row | **kept** — 10.10 → 9.50 G cycles, 14.21 → 12.89 G instructions. The scalar version ran 128 iterations of load/compare/add/store per tile; perf had put add 13% + cmp 6.6% + mov 3.5% + test 3.4% on integer work. It bought 6.6% rather than the 20% those percentages suggested, so a good part of that integer traffic belongs to the dot loop's own control flow, not the epilogue |

The kernel is memory-shaped, not instruction-shaped: every reordering that reduced instruction count
paid for it with stalls, and the one thing that helped (`vpbroadcastd` amortized over 2x the oc) was
about load-port pressure, not arithmetic.

## What did not work, recorded so it is not retried

* **oc-outer loop order** — every oc block re-reads the whole im2col buffer from DRAM (K times the
  activation, 371 MB for the largest dec layer). The t-block-outer order is what produced the win;
  keeping the activation tile in L1 and streaming weights from L2 was the whole story.
* **AVX-512 for the whole library** — 2.2× slower on the AR decode at every batch size.
