#pragma once
#include "asr_model.hpp"

#include <string>

namespace tsplash {

// A timed transcript as SubRip subtitles: one line of up to 42 columns each,
// where a Chinese or Japanese character takes two.
std::string srt(const Transcript &transcript);

} // namespace tsplash
