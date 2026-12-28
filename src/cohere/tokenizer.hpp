#pragma once
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace tsplash::cohere {

inline const std::string kSpace = "\xE2\x96\x81"; // ▁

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

// The encoding half of a tokenizer.json: byte pair encoding of text that is
// already normalised, with "▁" for a space.
class Bpe {
public:
  explicit Bpe(const std::filesystem::path &file);
  // A character outside the vocabulary becomes its bytes, "<0xNN>".
  std::vector<uint32_t> encode(const std::string &text) const;
  // The tokens' texts, with a character's bytes together as one text.
  std::vector<std::string> split(const std::string &text) const;
  uint32_t id(const std::string &piece) const { return ids_.at(piece); }

private:
  struct Merge {
    uint32_t rank, id;
  };
  std::unordered_map<std::string, uint32_t> ids_;
  std::unordered_map<uint32_t, std::string> pieces_;
  std::unordered_map<uint64_t, Merge> merges_; // by the pair's ids
};

// Whether text has no spaces between words: by the language or, if it was
// detected, by the text's script.
bool writtenWithoutSpaces(const std::string &text, const std::string &language);

// Joins the texts of a recording's chunks: with no space in Chinese and
// Japanese, by the language or, if it was detected, by the text's script.
std::string joinChunks(const std::vector<std::string> &texts, const std::string &language);

} // namespace tsplash::cohere
