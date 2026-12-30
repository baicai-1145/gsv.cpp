// Compare the optional AR kernels with the same CPU build's reference path.
// No model files required. Run in a separate process as this toggles GSV_VNNI.
#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void fill(float * p, int64_t n, unsigned seed) {
    for (int64_t i = 0; i < n; ++i) {
        seed = 1664525u * seed + 1013904223u;
        p[i] = (int(seed >> 16) - 32768) / 16384.f;
    }
}

static void check(ggml_context * ctx, ggml_tensor * y, int threads, const char * op, int size) {
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    std::vector<unsigned char> expected(ggml_nbytes(y));
    for (int fast : {0, 1}) {
        setenv("GSV_VNNI", fast ? "1" : "0", 1);
        std::memset(y->data, fast ? 0x55 : 0xaa, expected.size());
        if (ggml_graph_compute_with_ctx(ctx, graph, threads) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "%s compute failed\n", op);
            std::exit(1);
        }
        if (!fast) std::memcpy(expected.data(), y->data, expected.size());
        else if (std::memcmp(expected.data(), y->data, expected.size())) {
            std::fprintf(stderr, "%s mismatch, size=%d threads=%d\n", op, size, threads);
            std::exit(1);
        }
    }
    ggml_free(ctx);
}

static void matmul(int k, int n, int threads) {
    const int m = 264; // partial 128-row panel, including uneven thread splits
    auto * ctx = ggml_init({8*1024*1024, nullptr, false});
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, m);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    std::vector<float> weights(m*k);
    fill(weights.data(), m*k, 13);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, weights.data(), w->data, 0, m, k, nullptr);
    fill((float *)x->data, k*n, 17);
    auto * y = ggml_mul_mat(ctx, w, x);
    check(ctx, y, threads, "Q8", n);
}

static void attention(int n, int threads, int queries = 1) {
    auto * ctx = ggml_init({8*1024*1024, nullptr, false});
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, queries, 4);
    fill((float *)q->data, ggml_nelements(q), 1);
    auto kv = [&](int seed) {
        auto * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 4, n);
        fill((float *)t->data, ggml_nelements(t), seed);
        return ggml_cast(ctx, ggml_permute(ctx, t, 0, 2, 1, 3), GGML_TYPE_F16);
    };
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, queries);
    for (int j = 0; j < queries; ++j) {
        for (int i = 0; i < n; ++i) {
            const bool hidden = queries == 1 ? i % 23 < 10 : i >= 64 && i < 128;
            ((ggml_fp16_t *)mask->data)[j*n+i] = ggml_fp32_to_fp16(hidden ? -INFINITY : -0.01f*(i+j));
        }
    }
    auto * k = kv(2);
    auto * v = kv(3);
    check(ctx, ggml_flash_attn_ext(ctx, q, k, v, mask, 1.f/std::sqrt(32.f), 0.f, 0.f),
          threads, "KV", n);
}

int main() {
    setenv("GSV_EXACT_GEMM", "1", 1);
    for (int threads : {1, 2, 3}) {
        for (int k : {512, 2048, 2080})
            for (int n : {1, 3, 7, 8, 9, 17}) matmul(k, n, threads);
        for (int n : {31, 311, 511, 512, 531}) attention(n, threads);
        attention(141, threads, 65); // full masked tile and a partial last vector
        auto * ctx = ggml_init({8*1024*1024, nullptr, false});
        auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 257, 5);
        auto * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 257);
        fill((float *)a->data, 257*5, 5);
        fill((float *)b->data, 257, 7);
        check(ctx, ggml_add_act(ctx, a, b, GGML_ACT_RELU), threads, "ReLU", 257);
    }
    std::puts("AR_CPU_EXACT_OK");
}
