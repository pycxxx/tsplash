#pragma once
// How a tokenizer.json spells its tokens.

#include <optional>
#include <string>

namespace tsplash::cohere {

inline const std::string kSpace = "\xE2\x96\x81"; // ▁

// The byte that a piece "<0xNN>" stands for.
inline std::optional<unsigned char> byteOf(const std::string &piece) {
  if (piece.size() != 6 || !piece.starts_with("<0x") || piece[5] != '>') return std::nullopt;
  return static_cast<unsigned char>(std::stoul(piece.substr(3, 2), nullptr, 16));
}

inline std::string withSpaces(std::string piece) {
  for (size_t at = 0; (at = piece.find(kSpace, at)) != std::string::npos; ++at)
    piece.replace(at, kSpace.size(), " ");
  return piece;
}

// The length of a UTF-8 character, from its first byte.
inline size_t characterBytes(unsigned char first) {
  return first < 0x80 ? 1 : first < 0xE0 ? 2 : first < 0xF0 ? 3 : 4;
}

} // namespace tsplash::cohere
