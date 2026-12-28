#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace tsplash::cohere {

// The encoding half of a tokenizer.json: byte pair encoding of text that is
// already normalised, with "▁" for a space.
class Bpe {
public:
  explicit Bpe(const std::filesystem::path &file);
  // A character outside the vocabulary becomes its bytes, "<0xNN>".
  std::vector<uint32_t> encode(const std::string &text) const;
  const std::string &piece(uint32_t id) const { return pieces_.at(id); }
  uint32_t id(const std::string &piece) const { return ids_.at(piece); }

private:
  struct Merge {
    uint32_t rank, id;
  };
  std::unordered_map<std::string, uint32_t> ids_;
  std::unordered_map<uint32_t, std::string> pieces_;
  std::unordered_map<uint64_t, Merge> merges_; // by the pair's ids
};

} // namespace tsplash::cohere
