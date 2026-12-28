#include "cohere/bpe.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace tsplash::cohere {
namespace {

uint64_t pairOf(uint32_t a, uint32_t b) { return uint64_t(a) << 32 | b; }

size_t characterBytes(unsigned char first) {
  return first < 0x80 ? 1 : first < 0xE0 ? 2 : first < 0xF0 ? 3 : 4;
}

} // namespace

Bpe::Bpe(const std::filesystem::path &file) {
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:@(file.c_str())];
    if (!data) throw std::runtime_error("cannot read " + file.string());
    NSDictionary *root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    NSDictionary *model = [root isKindOfClass:[NSDictionary class]] ? root[@"model"] : nil;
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
    const size_t bytes = std::min(characterBytes(static_cast<unsigned char>(text[at])),
                                  text.size() - at);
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

} // namespace tsplash::cohere
