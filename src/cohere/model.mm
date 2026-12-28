#include "cohere/model.hpp"

#include "cohere/aligner.hpp"
#include "cohere/encoder.hpp"
#include "cohere/tokenizer.hpp"
#include "nn/decoder.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <future>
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

nn::WeightFormat formatOf(const LoadOptions &options) {
  return options.weights == LoadOptions::Weights::Bf16 ? nn::WeightFormat::Bf16
                                                       : nn::WeightFormat::Int8;
}

class Model final : public AsrModel {
public:
  Model(const std::filesystem::path &directory, const LoadOptions &options)
      : directory_(directory), config_(readConfig(directory / "config.json")),
        tokenizer_(directory / "tokenizer.json", config_.decoder.vocabulary),
        weights_(std::make_unique<Safetensors>(directory / "model.safetensors")),
        encoder_(gpu_, config_, *weights_, formatOf(options)),
        decoder_(gpu_, config_.decoder, *weights_, "transf_decoder._decoder.", formatOf(options)) {
    if (!options.draft.empty())
      decoder_.setDraft(nn::readDraftConfig(options.draft / "config.json", "cohere_asr_v2_dflash",
                                            config_.decoder),
                        Safetensors(options.draft / "model.safetensors"), options.draftTokens);
    weights_.reset(); // everything has been copied to the GPU's buffers
  }

  std::vector<Transcript> transcribe(std::span<const std::span<const float>> recordings,
                                     const TranscribeOptions &options, Timing *timing) override {
    const double start = now();
    const std::vector<uint32_t> prompt = promptTokens(options);
    if (options.timestamps && !aligner_) aligner_ = std::make_unique<Aligner>(directory_, config_);
    const std::vector<Chunk> chunks = chunksOf(recordings);
    Timing sum;
    std::vector<Transcript> results(recordings.size());
    std::vector<std::vector<std::string>> texts(recordings.size());
    const size_t batch = batchFor(std::min(chunks.size(), std::clamp<size_t>(options.batch, 1, 64)),
                                  options.timestamps);
    sum.batch = uint32_t(batch);
    for (size_t at = 0; at < chunks.size(); at += batch) {
      const std::span group(chunks.data() + at, std::min(batch, chunks.size() - at));
      reserve(group.size(), options.timestamps);
      std::vector<Job> jobs(group.size());
      for (size_t i = 0; i < jobs.size(); ++i)
        encode(group[i], i, options.timestamps, jobs[i], sum);
      std::vector<nn::Stream> streams(jobs.size());
      for (size_t i = 0; i < jobs.size(); ++i) streams[i].encoderRows = encoderRows(jobs[i].frames);
      sum.decoder += decoder_.greedy(prompt, streams);
      for (size_t i = 0; i < jobs.size(); ++i) {
        await(jobs[i].encoding);
        sum.encoder += gpuMilliseconds(jobs[i].encoding, jobs[i].encoding);
        jobs[i].text = tokenizer_.decode(streams[i].tokens);
      }
      if (options.timestamps) timeWords(jobs, options.language, sum);
      for (size_t i = 0; i < jobs.size(); ++i) {
        Transcript &result = results[group[i].recording];
        for (Word &word : jobs[i].words)
          result.words.push_back(
              {std::move(word.text), word.start + group[i].start, word.end + group[i].start});
        result.untimedChunks += !jobs[i].timed;
        texts[group[i].recording].push_back(std::move(jobs[i].text));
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
  struct Chunk {
    size_t recording;
    double start; // seconds
    std::span<const float> samples;
  };
  struct Job { // a chunk in the making
    uint32_t frames = 0;
    id<MTLCommandBuffer> encoding = nil;
    std::future<std::vector<float>> boundary; // the aligner's boundaryScores
    std::string text;
    std::vector<Word> words;
    bool timed = true;
  };
  struct Slot { // a job's buffers
    id<MTLBuffer> features = nil;
    id<MTLBuffer> ctcRows = nil, boundaryRows = nil; // the encoder's, for the aligner
  };

  static std::vector<Chunk> chunksOf(std::span<const std::span<const float>> recordings) {
    std::vector<Chunk> chunks;
    for (size_t i = 0; i < recordings.size(); ++i)
      for (const auto &[from, to] : splitAudio(recordings[i]))
        // Less than one spectrogram hop holds nothing to transcribe.
        if (to - from >= kHop)
          chunks.push_back({i, double(from) / kSampleRate, recordings[i].subspan(from, to - from)});
    return chunks;
  }

  // As many jobs at a time as wanted, or as half of the available memory has
  // room for. The transcripts do not depend on it.
  size_t batchFor(size_t wanted, bool timestamps) {
    if (wanted <= decoder_.reserved()) return wanted;
    const uint64_t each =
        decoder_.streamBytes() + featureBytes() + (timestamps ? 2 * rowBytes() : 0);
    // Reserving more drops the decoder's buffers first.
    const uint64_t room = gpu_.available() / 2 + decoder_.reserved() * decoder_.streamBytes();
    return std::clamp<size_t>(room / each, std::max(decoder_.reserved(), 1U), wanted);
  }

  uint64_t featureBytes() const { return uint64_t(kMaxFrames) * kMelBins * 4; }
  uint64_t rowBytes() const { return uint64_t(kEncoderCapacity) * config_.encoder.width * 4; }

  void reserve(size_t jobs, bool timestamps) {
    decoder_.reserve(uint32_t(jobs));
    if (slots_.size() < jobs) slots_.resize(jobs);
    for (Slot &slot : std::span(slots_.data(), jobs)) {
      if (!slot.features) slot.features = gpu_.buffer(featureBytes());
      if (!timestamps || slot.ctcRows) continue;
      slot.ctcRows = gpu_.buffer(rowBytes());
      slot.boundaryRows = gpu_.buffer(rowBytes());
    }
  }

  // Starts the encoder on the GPU and, for timestamps, the boundary head after
  // it on the CPU, both while the GPU goes on to decode.
  void encode(const Chunk &chunk, size_t index, bool timestamps, Job &job, Timing &sum) {
    @autoreleasepool {
      const Slot &slot = slots_[index];
      const double before = now();
      const std::vector<float> mel = logMel(chunk.samples);
      std::memcpy(slot.features.contents, mel.data(), mel.size() * 4);
      sum.features += now() - before;
      job.frames = uint32_t(mel.size() / kMelBins);
      std::vector<Encoder::Tap> taps;
      if (timestamps)
        taps = {{config_.alignment.ctcLayer, slot.ctcRows},
                {config_.alignment.boundaryLayer, slot.boundaryRows}};
      job.encoding = gpu_.commands();
      encoder_.record(job.encoding, slot.features, job.frames, decoder_.crossKeys(uint32_t(index)),
                      decoder_.crossValues(uint32_t(index)), taps);
      [job.encoding commit];
    }
    if (timestamps)
      job.boundary = std::async(std::launch::async, [this, index, &job] {
        await(job.encoding);
        const Slot &slot = slots_[index];
        return aligner_->boundaryScores(
            rowsOf(slot.boundaryRows, job),
            {static_cast<const float *>(slot.features.contents), size_t(job.frames) * kMelBins});
      });
  }

  void timeWords(std::vector<Job> &jobs, const std::string &language, Timing &sum) {
    const double before = now();
    std::vector<std::future<void>> timing;
    for (size_t i = 0; i < jobs.size(); ++i)
      timing.push_back(std::async(std::launch::async, [&, i] {
        Job &job = jobs[i];
        job.timed = aligner_->align(job.text, language, rowsOf(slots_[i].ctcRows, job),
                                    job.boundary.get(), job.words);
      }));
    for (auto &job : timing) job.get();
    sum.alignment += now() - before;
  }

  std::span<const float> rowsOf(id<MTLBuffer> rows, const Job &job) const {
    return {static_cast<const float *>(rows.contents),
            size_t(encoderRows(job.frames)) * config_.encoder.width};
  }

  std::vector<uint32_t> promptTokens(const TranscribeOptions &options) const {
    std::string language = "unklang";
    if (!options.language.empty()) {
      language = options.language;
      if (std::find(kLanguages.begin(), kLanguages.end(), language) == kLanguages.end())
        throw std::invalid_argument("unsupported language " + language);
    }
    return {tokenizer_.id(kSpace),
            tokenizer_.id("<|startofcontext|>"),
            tokenizer_.id("<|startoftranscript|>"),
            tokenizer_.id("<|pnc|>"),
            tokenizer_.id(options.clean ? "<|clean|>" : "<|verbatim|>"),
            tokenizer_.id("<|" + language + "|>")};
  }

  std::filesystem::path directory_;
  Gpu gpu_;
  Config config_;
  Tokenizer tokenizer_;
  std::unique_ptr<Safetensors> weights_;
  Encoder encoder_;
  nn::Decoder decoder_;
  std::vector<Slot> slots_;
  std::unique_ptr<Aligner> aligner_; // made when timestamps are first asked for
};

} // namespace

std::unique_ptr<AsrModel> load(const std::filesystem::path &directory, const LoadOptions &options) {
  return std::make_unique<Model>(directory, options);
}

} // namespace tsplash::cohere
