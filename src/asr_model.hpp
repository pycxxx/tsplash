#pragma once
// The one interface between an ASR model and everything that uses one: the
// CLI, the tests and the benchmark. A new model implements AsrModel and is
// added to loadAsrModel (asr_model.mm), which picks by config.json's model_type.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace tsplash {

struct LoadOptions {
  enum class Weights { Auto, Bf16, Int8 };
  Weights weights = Weights::Auto;
  std::filesystem::path draft; // a speculative decoding draft; empty for none
  uint32_t draftTokens = 0;    // proposed at a time; 0 for the model's default
};

struct TranscribeOptions {
  std::string language;    // empty: the model detects it
  bool clean = false;      // leave out fillers and repetitions
  uint32_t batch = 8;      // chunks decoded together, fewer if memory is short
  bool timestamps = false; // time each word
};

// Milliseconds of one call. Encoder and decoder are GPU time spans; alignment is
// what is left of timing the words after decoding.
struct Timing {
  double features = 0, encoder = 0, decoder = 0, alignment = 0, total = 0;
  uint32_t batch = 0;          // the most chunks decoded together
  uint32_t passes = 0;         // over the target, summed over the chunks
  uint32_t draftedTokens = 0;  // proposed by the draft
  uint32_t acceptedTokens = 0; // of those, kept
};

// In Chinese and Japanese a token, mostly a character. Punctuation of its own
// has no time and is left out.
struct Word {
  std::string text;
  double start, end; // seconds
};

struct Transcript {
  std::string text;
  std::vector<uint32_t> tokens; // of all chunks, without end tokens
  bool truncated = false;       // a chunk reached the model's token limit
  std::vector<Word> words;      // with TranscribeOptions::timestamps
  uint32_t untimedChunks = 0;   // whose text is too long for their audio to time
};

class AsrModel {
public:
  virtual ~AsrModel() = default;
  // 16 kHz mono recordings of any length, transcribed together.
  virtual std::vector<Transcript> transcribe(std::span<const std::span<const float>> recordings,
                                             const TranscribeOptions &options,
                                             Timing *timing = nullptr) = 0;
};

// Whether this Mac can run models. Loading one throws otherwise.
bool supported();

std::unique_ptr<AsrModel> loadAsrModel(const std::filesystem::path &directory,
                                       const LoadOptions &options = {});

} // namespace tsplash
