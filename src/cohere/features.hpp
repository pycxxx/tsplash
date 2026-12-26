#pragma once
// The feature extractor of Cohere Transcribe 2, as Transformers'
// CohereAsrFeatureExtractor computes it, its deterministic dither included.

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace tsplash::cohere {

inline constexpr uint32_t kSampleRate = 16000;
inline constexpr uint32_t kHop = 160;
inline constexpr uint32_t kMelBins = 128;
inline constexpr uint32_t kMaxChunkSamples = 35 * kSampleRate;
inline constexpr uint32_t kMaxFrames = kMaxChunkSamples / kHop;

// Sample ranges of at most 35 s; longer audio is cut at the quietest tenth of
// a second in the last 5 s of each.
std::vector<std::pair<size_t, size_t>> splitAudio(std::span<const float> samples);

// torch.randn(count) on the CPU after manual_seed(seed), for count >= 16.
std::vector<float> torchNormal(size_t count, uint32_t seed);

// Normalised log-mel features [frames][128] of one chunk, frames = samples / 160.
std::vector<float> logMel(std::span<const float> samples);

} // namespace tsplash::cohere
