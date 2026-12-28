#pragma once
#include <cstdint>
#include <filesystem>
#include <vector>

namespace tsplash {

inline constexpr uint32_t kSampleRate = 16000;

// A recording as 16 kHz mono samples in [-1, 1]. A 16 kHz mono 16-bit WAV is
// read exactly; Core Audio converts everything else it can open.
std::vector<float> readAudio(const std::filesystem::path &file);

} // namespace tsplash
