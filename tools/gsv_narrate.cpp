// Worker for gsv_narrate.py. The first JSON line is the reference transcript.
// Only one batch of BERT features and one segment of decoded audio are resident.
#include "gsv_engine.h"
#include "json.hpp"
#include "narrate_duration.h"
#include "pcm_wav.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using ids = std::vector<int32_t>;
using segment = gsv_engine::ar_batch_item;
constexpr int rate = 32000;
constexpr int max_steps = 1200;

void require(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error(message);
}

template<typename T>
T number(const char * input) {
    T value = 0;
    const auto * end = input + std::strlen(input);
    auto result = std::from_chars(input, end, value);
    require(result.ec == std::errc() && result.ptr == end, "invalid numeric argument");
    return value;
}

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

segment encode(gsv_engine & engine, const std::string & line, size_t index) {
    const auto row = nlohmann::json::parse(line);
    segment item;
    item.phones = row.at("phones").get<ids>();
    auto tokens = row.at("bert_ids").get<ids>();
    auto repeats = row.at("word2ph").get<ids>();
    size_t n = 0;
    for (auto r : repeats) {
        require(r >= 0 && r <= 256, "invalid word2ph count");
        n += r;
    }
    require(n > 0 && n <= 256 && n == item.phones.size() && tokens.size() <= 512 &&
            tokens.size() == repeats.size() + 2 && engine.bert_feature(tokens, repeats, item.bert) &&
            item.bert.size() == item.phones.size() * 1024, "invalid frontend or BERT output at row " + std::to_string(index));
    return item;
}

void emit(std::ofstream & stream, const std::vector<float> & wav) {
    float peak = 1.f;
    for (float v : wav) {
        if (!std::isfinite(v)) throw std::runtime_error("non-finite sample");
        peak = std::max(peak, std::abs(v));
    }
    std::string data;
    data.reserve(wav.size() * 2);
    for (float v : wav) svc::put_u16(data, (uint16_t) std::lround(32767.f * v / peak));
    stream.write(data.data(), data.size());
    require(stream.good(), "could not write PCM data");
}
} // namespace

int main(int argc, char ** argv) try {
    const double start = now();
    require(argc == 9 || argc == 10, "run tools/gsv_narrate.py, or provide rows.jsonl new.wav models bert.gguf ref.wav threads batch seed [retries]");
    gsv_engine_cfg cfg;
    cfg.model_dir = argv[3];
    cfg.bert_file = argv[4];
    cfg.version = "v2";
    cfg.n_threads = number<int>(argv[6]);
    const int batch = number<int>(argv[7]);
    const auto seed = number<uint64_t>(argv[8]);
    const int retries = argc == 10 ? number<int>(argv[9]) : 0;
    require(retries >= 0, "retries must be non-negative");
    require(cfg.n_threads > 0 && batch > 0, "threads and batch must be positive");
    std::ifstream records(argv[1]);
    std::string line;
    require(bool(std::getline(records, line)), "missing reference transcript");
    require(!std::ifstream(argv[2]).good(), "worker output already exists");
    std::unique_ptr<gsv_engine> engine(gsv_engine::load(cfg));
    require(engine && engine->sample_rate() == rate, "cannot load 32 kHz v2 models");
    ids codes;
    std::vector<float> ge, mel;
    int frames = 0;
    require(engine->prep_reference(argv[5], codes, ge, mel, frames), "cannot prepare reference audio");
    engine->release_reference_models();
    segment prompt = encode(*engine, line, 0);
    std::ofstream out(argv[2], std::ios::binary);
    require(out.good(), "cannot create output");
    out.seekp(44);
    const double setup = now() - start;
    double bert = 0, gpt = 0, sovits = 0;
    uint64_t samples = 0;
    size_t count = 0;
    narration_duration timing;
    for (;;) {
        double t = now();
        std::vector<segment> items;
        while ((int) items.size() < batch && std::getline(records, line)) {
            items.push_back(encode(*engine, line, count + items.size() + 1));
        }
        require(records.good() || records.eof(), "error reading frontend file");
        if (items.empty()) break;
        bert += now() - t;
        std::vector<ids> tokens;
        std::vector<int> gaps;
        std::vector<uint64_t> seeds(items.size(), seed);
        t = now();
        require(engine->ar_generate_batch(items, prompt.phones, prompt.bert, codes,
                                          max_steps, -1, seed, tokens, &seeds, nullptr, retries ? &gaps : nullptr) &&
                tokens.size() == items.size() && (!retries || gaps.size() == items.size()),
                "GPT batch failed at row " + std::to_string(count + 1));
        for (size_t j = 0; j < items.size(); ++j) {
            auto & chosen = tokens[j];
            const size_t phones = items[j].phones.size();
            int gap = retries ? gaps[j] : 0;
            for (int attempt = 0; attempt < retries; ++attempt) {
                const bool unfinished = chosen.empty() || chosen.size() >= max_steps;
                if (!unfinished && !gap && !timing.short_segment(phones, chosen.size())) break;
                // Only retry the suspected cutoff. Keep all other seeds and
                // the original sampling parameters, including the EOS rules.
                std::vector<ids> retry;
                std::vector<int> missed;
                const uint64_t next = seed + uint64_t(attempt) + 1;
                require(engine->ar_generate_batch({items[j]}, prompt.phones, prompt.bert, codes,
                                                  max_steps, -1, next, retry, nullptr, nullptr, &missed) &&
                        retry.size() == 1 && missed.size() == 1,
                        "GPT retry failed at row " + std::to_string(count + j + 1));
                const auto n = retry[0].size();
                std::fprintf(stderr, "retry segment=%zu attempt=%d phones=%zu original=%zu candidate=%zu gap=%d new_gap=%d\n",
                             count+j+1, attempt+1, phones, chosen.size(), n, gap, missed[0]);
                if (!n || n >= max_steps) continue;
                const bool shorter = timing.short_segment(phones, n);
                const bool prefer = missed[0] < gap || (missed[0] == gap && n > chosen.size());
                if (unfinished || (!shorter && prefer) || (shorter && n > chosen.size())) {
                    chosen.swap(retry[0]);
                    gap = missed[0];
                }
            }
            if (gap || timing.short_segment(phones, chosen.size())) {
                std::fprintf(stderr, "warning: check segment %zu for missing speech (gap=%d)\n", count+j+1, gap);
            } else {
                timing.observe(phones, chosen.size());
            }
        }
        gpt += now() - t;
        for (size_t j = 0; j < items.size(); ++j) {
            ++count;
            const auto & sem = tokens[j];
            require(!sem.empty() && sem.size() < max_steps,
                    "empty or unfinished generation, split segment " + std::to_string(count));
            const uint64_t length = sem.size() * (rate / 25);
            require((samples + length) * 2 <= UINT32_MAX - 36,
                    "RIFF size limit reached, use multiple input files");
            std::vector<float> wav;
            t = now();
            require(engine->synthesize(sem, items[j].phones, codes, prompt.phones, ge, mel, frames,
                                       0, 0.f, seed, wav) && wav.size() == length,
                    "SoVITS failed at segment " + std::to_string(count));
            sovits += now() - t;
            emit(out, wav);
            samples += length;
            std::printf("segment=%zu phones=%zu tokens=%zu samples=%zu\n", count, items[j].phones.size(),
                        sem.size(), wav.size());
            std::fflush(stdout);
        }
    }
    require(samples, "no narration segments");
    std::string header;
    svc::wav_header(header, rate, (uint32_t) (samples * 2));
    out.seekp(0);
    out.write(header.data(), header.size());
    out.close();
    require(out.good(), "could not finish WAV");
    std::printf("segments=%zu audio=%.3fs setup=%.3fs bert=%.3fs gpt=%.3fs sovits=%.3fs worker=%.3fs\n",
                count, samples / double(rate), setup, bert, gpt, sovits, now() - start);
    return 0;
} catch (const std::exception & exc) {
    std::fprintf(stderr, "gsv_narrate: %s\n", exc.what());
    return 1;
}
