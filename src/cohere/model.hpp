#pragma once
#include "asr_model.hpp"

namespace tsplash::cohere {
// Cohere Transcribe 2, 2B or Nano, from a directory of the official release.
std::unique_ptr<AsrModel> load(const std::filesystem::path &directory, const LoadOptions &options);
} // namespace tsplash::cohere
