#include "gsv_v2_tail.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #c); return 1; } } while (0)

int main(int argc, char ** argv) {
    using namespace gsv_v2_tail;
    // The total stride alone cannot determine the input shape of the shared layers.
    const std::vector<int> pro_k{20,16,8,2,2}, std_k{16,16,8,2,2};
    CHECK(compatible(768, {10,8,2,2,2}, pro_k, {1,3,5}, 3));
    CHECK(compatible(512, {10,8,2,2,2}, std_k, {1,3,5}, 3));
    CHECK(!compatible(768, {10,8,2,2,2}, std_k, {1,3,5}, 3));
    CHECK(!compatible(512, {10,8,2,2,2}, pro_k, {1,3,5}, 3));
    CHECK(!compatible(768, {10,4,2,4,2}, pro_k, {1,3,5}, 3));
    CHECK(!compatible(256, {10,8,2,2,2}, std_k, {1,3,5}, 3));
    CHECK(!compatible(512, {10,8,2,2,2}, std_k, {1,3,7}, 3));
    CHECK(!compatible(512, {10,8,2,2,2}, std_k, {1,3,5}, 2));

    // Two right-hand sides and a rank-deficient Gram matrix.
    const std::vector<float> gram = {2,0,2, 0,1,0, 2,0,2};
    const std::vector<float> rhs = {6,0,6, 0,2,0};
    std::vector<double> out;
    CHECK(project(gram, rhs, 1, out) && out.size() == 6);
    const double correct[] = {1.2,0,1.2,0,1,0};
    for (int i = 0; i < 6; ++i) CHECK(std::abs(out[i] - correct[i]) < 1e-8);
    CHECK(!project(gram, rhs, 0, out));
    CHECK(!project({NAN}, {1}, 1, out));
    CHECK(!project({0}, {INFINITY}, 1, out));
    CHECK(!project({1,1}, {1}, 1, out));
    CHECK(project({0}, {0}, 0.0001, out) && out[0] == 0);

    // Low-level high-frequency artifacts can pass an overall SNR check.
    std::vector<float> ref(32000), alt(ref.size());
    CHECK(!inspect(ref.data(), alt.data(), ref.size()).ok());
    CHECK(inspect(ref.data(), alt.data(), ref.size()).silent);
    for (int i = 0; i < int(ref.size()); ++i) {
        ref[i] = 0.2f*std::sin(0.06f*i) + 0.002f*std::sin(1.7f*i);
        alt[i] = 0.999f*ref[i];
    }
    CHECK(inspect(ref.data(), alt.data(), ref.size()).ok());
    for (int i = 0; i < int(ref.size()); ++i) alt[i] += 0.001f*std::sin(2.8f*i);
    auto r = inspect(ref.data(), alt.data(), ref.size());
    CHECK(r.snr > 40 && !r.ok() && !r.silent);
    alt = ref;
    alt.back() = std::numeric_limits<float>::quiet_NaN();
    CHECK(!inspect(ref.data(), alt.data(), ref.size()).ok());
    CHECK(!inspect(ref.data(), alt.data(), ref.size()).silent);

    // Optional real artifact checks, independent of the full SoVITS checkpoint.
    if (argc == 3) {
        network pro, std_v2, wrong;
        CHECK(pro.load(argv[1], 768));
        CHECK(std_v2.load(argv[2], 512));
        CHECK(!wrong.load(argv[1], 512));
    }
    for (int i = 3; i < argc; ++i) {
        network invalid;
        CHECK(!invalid.load(argv[i], 768));
    }
    std::puts("v2 shared decoder checks passed");
}
