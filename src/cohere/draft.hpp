#pragma once
// A speculative decoding draft, format version 1 of cohere-transcribe-2.0-dflash
// (docs/draft-format.md there).

#include "cohere/config.hpp"

#include <filesystem>
#include <vector>

namespace tsplash::cohere {

struct DraftConfig {
  std::vector<uint32_t> targetLayers; // per draft layer, whose cache it reads
  uint32_t proposals;                 // at most this many a pass
  uint32_t candidates, rank;          // the selector's
};

// Throws unless the draft fits this target.
DraftConfig readDraftConfig(const std::filesystem::path &file, const Config &target);

} // namespace tsplash::cohere
