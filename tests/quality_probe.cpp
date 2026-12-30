// Run the entire CPU v2 pipeline. The first row must transcribe reference.wav.
// quality_probe models BERT.gguf reference.wav rows.json output_dir
#include "gsv_engine.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace fs = std::filesystem;
using json = nlohmann::json;
using ids = std::vector<int32_t>;

template<typename T>
static void save(const fs::path & path, const std::vector<T> & data) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(data.data()), data.size() * sizeof(T));
    out.close();
    if (!out) throw std::runtime_error("cannot save " + path.string());
}

int main(int argc, char ** argv) try {
    if (argc != 6) throw std::runtime_error("expected models BERT.gguf reference.wav rows.json output_dir");
    gsv_engine_cfg cfg;
    cfg.model_dir = argv[1];
    cfg.n_threads = 2;
    cfg.version = "v2";
    cfg.bert_file = fs::absolute(argv[2]).string();
    cfg.v2_noise_scale = .5f;
    std::unique_ptr<gsv_engine> engine(gsv_engine::load(cfg));
    if (!engine || engine->sample_rate() != 32000) throw std::runtime_error("expected 32 kHz v2");
    const auto input = json::parse(std::ifstream(argv[4]));
    const auto & rows = input.at("rows");
    const auto seeds = input.at("seeds").get<std::vector<uint64_t>>();
    const fs::path dir(argv[5]);
    if (!rows.is_array() || rows.size() < 2 || seeds.empty() || !fs::create_directory(dir))
        throw std::runtime_error("invalid input or output directory exists");
    ids codes;
    std::vector<float> ge, mel, prompt;
    int mel_T = 0;
    if (!engine->prep_reference(argv[3], codes, ge, mel, mel_T))
        throw std::runtime_error("reference preparation failed");
    save(dir / "prompt.i32", codes);
    save(dir / "ge.f32", ge);
    std::cout << "prompt " << codes.size() << " codes, " << ge.size() << " speaker features" << std::endl;
    auto encode = [&](const json & row, std::vector<float> & feat) {
        auto phones = row.at("phones").get<ids>();
        auto tokens = row.at("bert_ids").get<ids>();
        auto reps = row.at("word2ph").get<ids>();
        if (phones.empty() || tokens.size() != reps.size()+2 ||
            !engine->bert_feature(tokens, reps, feat) || feat.size() != 1024 * phones.size())
            throw std::runtime_error("unaligned features");
        return phones;
    };
    const auto reference = encode(rows.at(0), prompt);
    for (size_t i = 1; i < rows.size(); ++i) {
        std::vector<float> feat;
        auto start = std::chrono::steady_clock::now();
        auto phones = encode(rows.at(i), feat);
        const auto bert_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        for (auto seed : seeds) {
            if (seed != seeds.front() && i > input.value("repeat_first", rows.size()-1)) continue;
            const auto id = std::to_string(seed) + "_" + std::to_string(i-1);
            ids sem;
            if (!engine->ar_generate(phones, feat, reference, prompt, codes, 2000, -1, seed, sem)
                || sem.empty() || sem.size() >= 2000)
                throw std::runtime_error("AR failed " + id);
            std::vector<float> audio;
            if (!engine->synthesize(sem, phones, codes, reference, ge, mel, mel_T, 0, 0, seed, audio)
                || audio.size() != sem.size() * 1280)
                throw std::runtime_error("decode failed " + id);
            float peak = 0;
            for (float x : audio) {
                if (!std::isfinite(x)) throw std::runtime_error("nonfinite audio");
                peak = std::max(peak, std::abs(x));
            }
            std::vector<int16_t> pcm;
            pcm.reserve(audio.size());
            for (float x : audio) pcm.push_back((int16_t) std::lround(32767.f * x / std::max(peak, 1.f)));
            save(dir / (id + ".i32"), sem);
            save(dir / (id + ".tmp"), pcm);
            fs::rename(dir / (id + ".tmp"), dir / (id + ".pcm"));
            std::cout << id << " " << sem.size() << " " << peak << " " << bert_ms << std::endl;
        }
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
