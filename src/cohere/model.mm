#include "cohere/model.hpp"

#include "cohere/decoder.hpp"
#include "cohere/encoder.hpp"
#include "cohere/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace tsplash::cohere {
namespace {

constexpr std::array kLanguages = {"ar", "de", "el", "en", "es", "fr", "it",
                                   "ja", "ko", "nl", "pl", "pt", "vi", "zh"};

double now() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

WeightFormat formatOf(const LoadOptions &options) {
  return options.weights == LoadOptions::Weights::Bf16 ? WeightFormat::Bf16 : WeightFormat::Int8;
}

class Model final : public AsrModel {
public:
  Model(const std::filesystem::path &directory, const LoadOptions &options)
      : config_(readConfig(directory / "config.json")),
        tokenizer_(directory / "tokenizer.json", config_.decoder.vocabulary),
        weights_(std::make_unique<Safetensors>(directory / "model.safetensors")),
        encoder_(gpu_, config_, *weights_, formatOf(options)),
        decoder_(gpu_, config_, *weights_, formatOf(options)) {
    if (!options.draft.empty())
      decoder_.setDraft(readDraftConfig(options.draft / "config.json", config_),
                        Safetensors(options.draft / "model.safetensors"), options.draftTokens);
    weights_.reset(); // everything has been copied to the GPU's buffers
  }

  std::vector<Transcript> transcribe(std::span<const std::span<const float>> recordings,
                                     const TranscribeOptions &options, Timing *timing) override {
    const double start = now();
    const std::vector<uint32_t> prompt = promptTokens(options);
    struct Chunk {
      size_t recording;
      std::span<const float> samples;
    };
    std::vector<Chunk> chunks;
    for (size_t i = 0; i < recordings.size(); ++i)
      for (const auto &[from, to] : splitAudio(recordings[i]))
        // Less than one spectrogram hop holds nothing to transcribe.
        if (to - from >= kHop) chunks.push_back({i, recordings[i].subspan(from, to - from)});

    Timing sum;
    std::vector<Transcript> results(recordings.size());
    std::vector<std::vector<std::string>> texts(recordings.size());
    const size_t batch = std::clamp<size_t>(options.batch, 1, 64);
    for (size_t at = 0; at < chunks.size(); at += batch) {
      const std::span group(chunks.data() + at, std::min(batch, chunks.size() - at));
      std::vector<Stream> streams(group.size());
      decoder_.reserve(uint32_t(group.size()));
      while (features_.size() < group.size())
        features_.push_back(gpu_.buffer(uint64_t(kMaxFrames) * kMelBins * 4));
      std::vector<id<MTLCommandBuffer>> encoding;
      for (size_t i = 0; i < group.size(); ++i) {
        @autoreleasepool {
          const double before = now();
          const std::vector<float> mel = logMel(group[i].samples);
          std::memcpy(features_[i].contents, mel.data(), mel.size() * 4);
          sum.features += now() - before;
          const uint32_t frames = uint32_t(mel.size() / kMelBins);
          streams[i].encoderRows = encoderRows(frames);
          id<MTLCommandBuffer> commands = gpu_.commands();
          encoder_.record(commands, features_[i], frames, decoder_.crossKeys(uint32_t(i)),
                          decoder_.crossValues(uint32_t(i)));
          [commands commit];
          encoding.push_back(commands);
        }
      }
      sum.decoder += decoder_.greedy(prompt, streams);
      for (id<MTLCommandBuffer> commands : encoding) {
        await(commands);
        sum.encoder += gpuMilliseconds(commands, commands);
      }
      for (size_t i = 0; i < group.size(); ++i) {
        Transcript &result = results[group[i].recording];
        texts[group[i].recording].push_back(tokenizer_.decode(streams[i].tokens));
        result.tokens.insert(result.tokens.end(), streams[i].tokens.begin(),
                             streams[i].tokens.end());
        result.truncated |= streams[i].truncated;
        sum.passes += streams[i].counts.passes;
        sum.draftedTokens += streams[i].counts.proposed;
        sum.acceptedTokens += streams[i].counts.accepted;
      }
    }
    for (size_t i = 0; i < results.size(); ++i)
      results[i].text = joinChunks(texts[i], options.language);
    sum.total = now() - start;
    if (timing) *timing = sum;
    return results;
  }

private:
  std::vector<uint32_t> promptTokens(const TranscribeOptions &options) const {
    std::string language = "unklang";
    if (!options.language.empty()) {
      language = options.language;
      if (std::find(kLanguages.begin(), kLanguages.end(), language) == kLanguages.end())
        throw std::invalid_argument("unsupported language " + language);
    }
    return {tokenizer_.id("\xE2\x96\x81"),
            tokenizer_.id("<|startofcontext|>"),
            tokenizer_.id("<|startoftranscript|>"),
            tokenizer_.id("<|pnc|>"),
            tokenizer_.id(options.clean ? "<|clean|>" : "<|verbatim|>"),
            tokenizer_.id("<|" + language + "|>")};
  }

  Gpu gpu_;
  Config config_;
  Tokenizer tokenizer_;
  std::unique_ptr<Safetensors> weights_;
  Encoder encoder_;
  Decoder decoder_;
  std::vector<id<MTLBuffer>> features_;
};

} // namespace

std::unique_ptr<AsrModel> load(const std::filesystem::path &directory, const LoadOptions &options) {
  return std::make_unique<Model>(directory, options);
}

} // namespace tsplash::cohere
