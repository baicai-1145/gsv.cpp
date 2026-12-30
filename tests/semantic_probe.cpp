// Run real sampled GPT sequences for pre-tokenized Chinese test cases.
// Compare the resulting directories with tests/compare_semantics.py.
#include "gsv_ar.h"
#include "gsv_bert.h"
#include "json.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>

using ids = std::vector<int32_t>;
using json = nlohmann::json;

struct Text {
    ids phones;
    std::vector<float> feat; // time-major until concatenation
};

static Text encode(gsv_bert & bert, const json & row) {
    auto tokens = row.at("bert_ids").get<ids>();
    auto reps = row.at("word2ph").get<ids>();
    Text text{row.at("phones").get<ids>(), {}};
    if (reps.empty() || reps.size() + 2 != tokens.size() || tokens.size() > size_t(bert.max_pos()))
        throw std::runtime_error("invalid token count");
    std::vector<float> x;
    bert.encode_feat(tokens.data(), (int) tokens.size(), x);
    if (x.size() != 1024 * reps.size()) throw std::runtime_error("bad BERT output");
    for (size_t t = 0; t < reps.size(); ++t) {
        if (reps[t] < 0 || text.feat.size() / 1024 + reps[t] > text.phones.size())
            throw std::runtime_error("bad word2ph");
        for (int i = 0; i < reps[t]; ++i)
            for (int k = 0; k < 1024; ++k)
                text.feat.push_back(x[k * reps.size() + t]);
    }
    if (text.feat.size() != 1024 * text.phones.size()) throw std::runtime_error("unaligned features");
    return text;
}

// Dump aligned time-major feature pairs for calibrating a student's linear head.
// Neither semantic tokens nor phone counts are used here.
static void features(const char * model, bool student, const json & rows,
                     const std::filesystem::path & path) {
    gsv_bert_cfg cfg;
    cfg.n_threads = 2;
    std::unique_ptr<gsv_bert> bert(gsv_bert::load(model, cfg));
    if (!bert || bert->hidden() != 1024) throw std::runtime_error("bad BERT");
    std::ofstream out(path, std::ios::binary);
    for (const auto & row : rows) {
        auto x = row.at("bert_ids").get<ids>();
        if (x.size() < 3 || x.size() > size_t(bert->max_pos()))
            throw std::runtime_error("invalid token count");
        std::vector<float> h;
        std::vector<std::vector<float>> layers;
        if (student) bert->encode_layers(x.data(), (int)x.size(), h, layers);
        else bert->encode_feat(x.data(), (int)x.size(), h);
        const size_t stride = student ? x.size() : x.size() - 2;
        if (h.size() != stride * (student ? 768 : 1024))
            throw std::runtime_error("unexpected feature shape");
        for (size_t t = 0; t < x.size() - 2; ++t)
            for (size_t k = 0; k < h.size() / stride; ++k)
                out.write(reinterpret_cast<const char *>(&h[k * stride + t + student]), sizeof(float));
    }
    out.close();
    if (!out) throw std::runtime_error("feature write failed");
}

int main(int argc, char ** argv) try {
    if (argc == 6 && std::string(argv[1]) == "--features") {
        const auto rows = json::parse(std::ifstream(argv[4])).at("rows");
        const std::filesystem::path dir(argv[5]);
        if (rows.empty() || !rows.is_array() || !std::filesystem::create_directory(dir))
            throw std::runtime_error("empty data or output directory already exists");
        features(argv[2], true, rows, dir / "student.f32");
        features(argv[3], false, rows, dir / "teacher.f32");
        return 0;
    }
    if (argc != 6) {
        std::cerr << "usage: semantic_probe AR.gguf BERT.gguf cases.json NEW_DIR SEED\n";
        std::cerr << "       semantic_probe --features STUDENT.gguf TEACHER.gguf cases.json NEW_DIR\n";
        return 2;
    }
    const auto seed = std::stoull(argv[5]);
    const auto data = json::parse(std::ifstream(argv[3]));
    const auto & rows = data.at("rows");
    if (rows.empty() || !rows.is_array()) throw std::runtime_error("expected text rows, prompt first");
    gsv_bert_cfg bc;
    gsv_ar_cfg ac;
    bc.n_threads = ac.n_threads = 2;
    std::unique_ptr<gsv_bert> bert(gsv_bert::load(argv[2], bc));
    std::unique_ptr<gsv_ar> ar(gsv_ar::load(argv[1], ac));
    if (!bert || !ar || bert->hidden() != 1024 || ar->eos() != 1024)
        throw std::runtime_error("bad models");
    const auto prompt = encode(*bert, rows.at(0));
    const auto codes = data.at("codes").get<ids>();
    const std::filesystem::path dir(argv[4]);
    if (codes.empty() || !std::filesystem::create_directory(dir))
        throw std::runtime_error("empty prompt or output directory already exists");
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto target = encode(*bert, rows.at(i));
        gsv_ar_request req;
        req.prompt = codes;
        req.phones = prompt.phones;
        req.phones.insert(req.phones.end(), target.phones.begin(), target.phones.end());
        req.bert.reserve(1024 * req.phones.size());
        for (int k = 0; k < 1024; ++k)
            for (auto part : {&prompt, &target})
                for (size_t t = 0; t < part->phones.size(); ++t)
                    req.bert.push_back(part->feat[t * 1024 + k]);
        constexpr int limit = 2000;
        auto out = ar->generate({req}, gsv_sampler_cfg{}, seed, -1, limit);
        if (out.tokens.size() != 1 || out.lens.size() != 1 || out.lens[0] >= limit ||
            out.tokens[0].size() != codes.size() + out.lens[0])
            throw std::runtime_error("missing natural EOS");
        // With early_stop disabled, only a sampled EOS can stop before the limit.
        // generate strips that final token from the result.
        auto & tokens = out.tokens.front();
        tokens.push_back(ar->eos());
        std::ofstream file(dir / (std::to_string(i) + ".i32"), std::ios::binary);
        file.write((const char *)(tokens.data() + codes.size()), (out.lens[0] + 1) * sizeof(int32_t));
        file.close();
        if (!file) throw std::runtime_error("token write failed");
        std::cout << "case " << i << " tokens " << out.lens[0] << " EOS" << std::endl;
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
