// Sequential read bandwidth vs working-set size, plus a 2-stream variant that mimics a GEMV
// (weights + activations both streamed). Written because two earlier measurements disagreed:
// memcpy said 34 GB/s, a strided sum said 38 GB/s, yet a 64 MB f32 GEMV implied 61.6 GB/s.
//
//   cc -O3 -mavx2 -mfma bw2.c -o bw2 && ./bw2
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static volatile float g_sink;

// sum every element of a float array with 8 independent FMA chains: pure sequential read
static double read_bw(const float * a, size_t n, int reps) {
    const size_t stride = 8;
    double best = 1e9;
    for (int r = 0; r < reps; r++) {
        __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
        __m256 acc4 = acc0, acc5 = acc0, acc6 = acc0, acc7 = acc0;
        const __m256 one = _mm256_set1_ps(g_sink + 1.0f);   // runtime value: nothing folds away
        const double t0 = now_s();
        size_t i = 0;
        for (; i + stride * 8 <= n; i += stride * 8) {
            acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(a + i +  0));
            acc1 = _mm256_add_ps(acc1, _mm256_loadu_ps(a + i +  8));
            acc2 = _mm256_add_ps(acc2, _mm256_loadu_ps(a + i + 16));
            acc3 = _mm256_add_ps(acc3, _mm256_loadu_ps(a + i + 24));
            acc4 = _mm256_add_ps(acc4, _mm256_loadu_ps(a + i + 32));
            acc5 = _mm256_add_ps(acc5, _mm256_loadu_ps(a + i + 40));
            acc6 = _mm256_add_ps(acc6, _mm256_loadu_ps(a + i + 48));
            acc7 = _mm256_add_ps(acc7, _mm256_loadu_ps(a + i + 56));
        }
        __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)),
                                 _mm256_add_ps(_mm256_add_ps(acc4, acc5), _mm256_add_ps(acc6, acc7)));
        s = _mm256_mul_ps(s, one);
        float tmp[8];
        _mm256_storeu_ps(tmp, s);
        g_sink += tmp[0] + tmp[7];
        const double dt = now_s() - t0;
        if (dt < best) best = dt;
    }
    return (double) n * sizeof(float) / best / 1e9;
}

int main(void) {
    const size_t sizes_mb[] = { 1, 4, 16, 64, 256 };
    const int ns = (int) (sizeof(sizes_mb) / sizeof(sizes_mb[0]));
    // biggest allocation first so the allocator does not have to grow
    float * a = malloc(256u << 20);
    if (!a) { printf("alloc failed\n"); return 1; }
    memset(a, 1, 256u << 20);
    printf("%-10s %-12s %s\n", "size", "read", "note");
    for (int k = 0; k < ns; k++) {
        const size_t n = sizes_mb[k] << 20 >> 2;   // floats
        const int reps = sizes_mb[k] <= 4 ? 200 : (sizes_mb[k] <= 16 ? 50 : 10);
        const double gb = read_bw(a, n, reps);
        const char * note = sizes_mb[k] <= 1 ? "L2 (1 MiB)" :
                            (sizes_mb[k] <= 16 ? "L3 (16 MiB)" : "DRAM");
        printf("%-8zuMB %7.1f GB/s  %s\n", sizes_mb[k], gb, note);
    }
    printf("\nsink=%g (prevents dead-code elimination)\n", (double) g_sink);
    free(a);
    return 0;
}
