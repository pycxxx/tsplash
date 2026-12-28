#pragma once
// A speculative decoding draft, format version 2 of cohere-transcribe-2.0-dflash
// (docs/draft-format.md there).

#include "nn/config.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace tsplash::nn {

struct DraftConfig {
  std::vector<uint32_t> targetLayers;  // per draft layer, whose cross-attention cache it reads
  std::vector<uint32_t> contextLayers; // the target layers whose outputs are its context
  uint32_t proposals;                  // at most this many a pass
  uint32_t candidates, rank;           // the selector's
};

// Throws unless the draft is of this model_type and fits the target.
DraftConfig readDraftConfig(const std::filesystem::path &file, const std::string &modelType,
                            const DecoderConfig &target);

} // namespace tsplash::nn
