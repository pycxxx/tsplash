#include "cohere/tokenizer.hpp"

#import <Foundation/Foundation.h>

#include <stdexcept>

namespace tsplash::cohere {
namespace {

constexpr std::string_view kSpace = "\xE2\x96\x81"; // ▁

int byteOf(const std::string &piece) {
  if (piece.size() != 6 || piece.compare(0, 3, "<0x") != 0 || piece[5] != '>') return -1;
  return int(std::stoul(piece.substr(3, 2), nullptr, 16));
}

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
    NSData *data = [NSData dataWithContentsOfFile:@(file.c_str())];
    if (!data) throw std::runtime_error("cannot read " + file.string());
    NSDictionary *root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    if (![root isKindOfClass:[NSDictionary class]] ||
        ![root[@"model"][@"vocab"] isKindOfClass:[NSDictionary class]])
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
    std::string piece = pieces_[token];
    if (const int byte = byteOf(piece); byte >= 0) {
      bytes.push_back(char(byte));
      continue;
    }
    flush();
    for (size_t at = 0; (at = piece.find(kSpace, at)) != std::string::npos; ++at)
      piece.replace(at, kSpace.size(), " ");
    text += piece;
  }
  flush();
  return strip(text);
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
