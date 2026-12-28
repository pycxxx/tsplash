#pragma once
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace tsplash::cohere {

// The decoding half of tokenizer.json: pieces with "▁" for a space, bytes as
// "<0xNN>", and special tokens, which text leaves out.
class Tokenizer {
public:
  explicit Tokenizer(const std::filesystem::path &file, uint32_t vocabulary);
  uint32_t id(const std::string &piece) const; // throws if there is none
  std::string decode(std::span<const uint32_t> tokens) const;

private:
  std::vector<std::string> pieces_;
  std::vector<bool> special_;
  std::unordered_map<std::string, uint32_t> ids_;
};

// Whether text has no spaces between words: by the language or, if it was
// detected, by the text's script.
bool writtenWithoutSpaces(const std::string &text, const std::string &language);

// Joins the texts of a recording's chunks: with no space in Chinese and
// Japanese, by the language or, if it was detected, by the text's script.
std::string joinChunks(const std::vector<std::string> &texts, const std::string &language);

} // namespace tsplash::cohere
