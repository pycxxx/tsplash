#include "cohere/tokenizer.hpp"

#include "core/json.hpp"

#include <algorithm>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <utility>

namespace tsplash::cohere {
namespace {

// The byte that a piece "<0xNN>" stands for.
std::optional<unsigned char> byteOf(const std::string &piece) {
  if (piece.size() != 6 || !piece.starts_with("<0x") || piece[5] != '>') return std::nullopt;
  return static_cast<unsigned char>(std::stoul(piece.substr(3, 2), nullptr, 16));
}

std::string withSpaces(std::string piece) {
  for (size_t at = 0; (at = piece.find(kSpace, at)) != std::string::npos; ++at)
    piece.replace(at, kSpace.size(), " ");
  return piece;
}

// The length of a UTF-8 character, from its first byte.
size_t characterBytes(unsigned char first) {
  return first < 0x80 ? 1 : first < 0xE0 ? 2 : first < 0xF0 ? 3 : 4;
}

uint64_t pairOf(uint32_t a, uint32_t b) { return uint64_t(a) << 32 | b; }

std::string strip(const std::string &text) {
  const char *spaces = " \t\n\r\f\v";
  const size_t first = text.find_first_not_of(spaces);
  if (first == std::string::npos) return "";
  return text.substr(first, text.find_last_not_of(spaces) - first + 1);
}

bool mostlyChineseOrJapanese(const std::string &text) {
  @autoreleasepool {
    NSCharacterSet *letters = [NSCharacterSet letterCharacterSet]; // categories L* and M*
    NSCharacterSet *marks = [NSCharacterSet nonBaseCharacterSet];  // M*
    NSData *wide = [@(text.c_str()) dataUsingEncoding:NSUTF32LittleEndianStringEncoding];
    const auto *points = static_cast<const uint32_t *>(wide.bytes);
    size_t total = 0, matching = 0;
    for (size_t i = 0; i < wide.length / 4; ++i) {
      const uint32_t c = points[i];
      if (![letters longCharacterIsMember:c] || [marks longCharacterIsMember:c]) continue;
      ++total;
      matching += (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) ||
                  (c >= 0x20000 && c <= 0x2A6DF) || (c >= 0x2A700 && c <= 0x2CEAF) ||
                  (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F) ||
                  (c >= 0x3040 && c <= 0x30FF) || (c >= 0x31F0 && c <= 0x31FF) ||
                  (c >= 0xFF66 && c <= 0xFF9F);
    }
    return 2 * matching > total;
  }
}

} // namespace

Tokenizer::Tokenizer(const std::filesystem::path &file, uint32_t vocabulary)
    : pieces_(vocabulary), special_(vocabulary) {
  @autoreleasepool {
    NSDictionary *root = readJson(file);
    if (![root[@"model"][@"vocab"] isKindOfClass:[NSDictionary class]])
      throw std::runtime_error("not a tokenizer: " + file.string());
    const auto add = [&](NSString *piece, NSNumber *number, bool special) {
      const uint64_t token = number.unsignedLongLongValue;
      if (token >= vocabulary)
        throw std::runtime_error("the tokenizer has tokens the model does not");
      pieces_[token] = piece.UTF8String;
      special_[token] = special;
      ids_[piece.UTF8String] = uint32_t(token);
    };
    NSDictionary *vocab = root[@"model"][@"vocab"];
    for (NSString *piece in vocab) add(piece, vocab[piece], false);
    for (NSDictionary *token in root[@"added_tokens"])
      add(token[@"content"], token[@"id"], [token[@"special"] boolValue]);
  }
}

uint32_t Tokenizer::id(const std::string &piece) const {
  const auto found = ids_.find(piece);
  if (found == ids_.end()) throw std::runtime_error("the tokenizer has no token " + piece);
  return found->second;
}

std::string Tokenizer::decode(std::span<const uint32_t> tokens) const {
  std::string text, bytes;
  // A run of byte tokens is text if it is UTF-8, and one U+FFFD a byte if not.
  const auto flush = [&] {
    if (bytes.empty()) return;
    @autoreleasepool {
      if ([[NSString alloc] initWithBytes:bytes.data()
                                   length:bytes.size()
                                 encoding:NSUTF8StringEncoding])
        text += bytes;
      else
        for (size_t i = 0; i < bytes.size(); ++i) text += "\xEF\xBF\xBD";
    }
    bytes.clear();
  };
  for (uint32_t token : tokens) {
    if (token >= pieces_.size() || special_[token]) continue;
    if (const auto byte = byteOf(pieces_[token])) {
      bytes.push_back(char(*byte));
      continue;
    }
    flush();
    text += withSpaces(pieces_[token]);
  }
  flush();
  return strip(text);
}

Bpe::Bpe(const std::filesystem::path &file) {
  @autoreleasepool {
    NSDictionary *model = readJson(file)[@"model"];
    if (![model[@"type"] isEqual:@"BPE"] || ![model[@"byte_fallback"] isEqual:@YES])
      throw std::runtime_error("not a BPE tokenizer with byte fallback: " + file.string());
    NSDictionary *vocab = model[@"vocab"];
    for (NSString *piece in vocab) {
      const uint32_t id = [vocab[piece] unsignedIntValue];
      ids_[piece.UTF8String] = id;
      pieces_[id] = piece.UTF8String;
    }
    uint32_t rank = 0;
    for (NSArray *pair in model[@"merges"]) {
      if (![pair isKindOfClass:[NSArray class]] || pair.count != 2)
        throw std::runtime_error("unsupported merges in " + file.string());
      const std::string a = [pair[0] UTF8String], b = [pair[1] UTF8String];
      merges_.try_emplace(pairOf(ids_.at(a), ids_.at(b)), Merge{rank++, ids_.at(a + b)});
    }
  }
}

std::vector<uint32_t> Bpe::encode(const std::string &text) const {
  std::vector<uint32_t> tokens;
  for (size_t at = 0; at < text.size();) {
    const size_t bytes =
        std::min(characterBytes(static_cast<unsigned char>(text[at])), text.size() - at);
    if (const auto found = ids_.find(text.substr(at, bytes)); found != ids_.end())
      tokens.push_back(found->second);
    else
      for (size_t i = 0; i < bytes; ++i) {
        char name[8];
        std::snprintf(name, sizeof name, "<0x%02X>", static_cast<unsigned char>(text[at + i]));
        tokens.push_back(ids_.at(name));
      }
    at += bytes;
  }
  while (tokens.size() > 1) { // the first of the best-ranked pairs
    Merge best{UINT32_MAX, 0};
    size_t where = 0;
    for (size_t i = 0; i + 1 < tokens.size(); ++i)
      if (const auto found = merges_.find(pairOf(tokens[i], tokens[i + 1]));
          found != merges_.end() && found->second.rank < best.rank) {
        best = found->second;
        where = i;
      }
    if (best.rank == UINT32_MAX) break;
    tokens[where] = best.id;
    tokens.erase(tokens.begin() + long(where) + 1);
  }
  return tokens;
}

std::vector<std::string> Bpe::split(const std::string &text) const {
  std::string marked = kSpace;
  for (char c : text)
    if (c == ' ')
      marked += kSpace;
    else
      marked += c;
  std::vector<std::string> parts;
  std::string bytes;
  size_t missing = 0;
  for (uint32_t token : encode(marked)) {
    const std::string &piece = pieces_.at(token);
    if (const auto byte = byteOf(piece)) {
      if (bytes.empty()) missing = characterBytes(*byte);
      bytes += char(*byte);
      if (bytes.size() == missing) parts.push_back(std::exchange(bytes, {}));
      continue;
    }
    parts.push_back(withSpaces(piece));
  }
  return parts;
}

bool writtenWithoutSpaces(const std::string &text, const std::string &language) {
  return language.empty() ? mostlyChineseOrJapanese(text) : language == "zh" || language == "ja";
}

std::string joinChunks(const std::vector<std::string> &texts, const std::string &language) {
  std::string spaced, joined;
  for (const std::string &text : texts) {
    if (text.empty()) continue;
    if (!spaced.empty()) spaced += ' ';
    spaced += text;
    joined += text;
  }
  return writtenWithoutSpaces(joined, language) ? joined : spaced;
}

} // namespace tsplash::cohere
