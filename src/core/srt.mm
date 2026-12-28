#include "core/srt.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string_view>

namespace tsplash {
namespace {

constexpr double kColumns = 42;
constexpr double kPause = 0.7, kLongest = 7; // seconds
// The last word before music or silence can be timed far into it.
constexpr double kLongestWord = 2;

size_t columns(std::string_view text) {
  size_t count = 0;
  for (size_t i = 0; i < text.size(); ++i) {
    const auto byte = static_cast<unsigned char>(text[i]);
    if ((byte & 0xC0) == 0x80) continue;
    // From U+2E80 on, but for Hangul, whose words have spaces like Latin ones.
    const bool wide = byte >= 0xE3 && byte != 0xEF && !(byte >= 0xEA && byte <= 0xED);
    count += wide ? 2 : 1;
  }
  return count;
}

std::string_view trimmed(std::string_view text) {
  while (!text.empty() && text.front() == ' ') text.remove_prefix(1);
  while (!text.empty() && text.back() == ' ') text.remove_suffix(1);
  return text;
}

constexpr std::array<std::string_view, 7> kSentenceEnds = {".", "?", "!", "。", "？", "！", "؟"};
constexpr std::array<std::string_view, 7> kClauseEnds = {",", ";", ":", "，", "、", "；", "،"};

bool endsWithAny(std::string_view text, const std::array<std::string_view, 7> &marks) {
  return std::any_of(marks.begin(), marks.end(), [&](auto mark) { return text.ends_with(mark); });
}

// Whether a word starts at each byte, found by dictionary in Chinese and Japanese.
std::vector<bool> wordBoundaries(const std::string &text) {
  std::vector<bool> result(text.size() + 1);
  @autoreleasepool {
    NSString *string = @(text.c_str());
    if (!string) return result;
    const auto range = CFRangeMake(0, CFIndex(string.length));
    CFStringTokenizerRef tokenizer = CFStringTokenizerCreate(
        nullptr, (__bridge CFStringRef)string, range, kCFStringTokenizerUnitWordBoundary, nullptr);
    size_t bytes = 0;
    CFIndex units = 0;
    while (CFStringTokenizerAdvanceToNextToken(tokenizer) != kCFStringTokenizerTokenNone) {
      const CFIndex start = CFStringTokenizerGetCurrentTokenRange(tokenizer).location;
      bytes += [[string substringWithRange:NSMakeRange(NSUInteger(units), NSUInteger(start - units))]
          lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
      units = start;
      if (bytes < result.size()) result[bytes] = true;
    }
    CFRelease(tokenizer);
  }
  return result;
}

std::string clock(double seconds) {
  const long ms = std::lround(seconds * 1000);
  char out[32];
  std::snprintf(out, sizeof out, "%02ld:%02ld:%02ld,%03ld", ms / 3600000, ms / 60000 % 60,
                ms / 1000 % 60, ms % 1000);
  return out;
}

} // namespace

std::string srt(const Transcript &transcript) {
  const std::string_view text = transcript.text;
  const auto &words = transcript.words;
  // Where each word's text starts: what follows it, such as punctuation, is
  // shown with it.
  std::vector<size_t> starts;
  size_t at = 0;
  for (const Word &word : words) {
    const size_t found = text.find(word.text, at);
    starts.push_back(found == text.npos ? at : found);
    at = found == text.npos ? at : found + word.text.size();
  }
  if (!starts.empty()) starts[0] = 0;
  starts.push_back(text.size());
  const auto endOf = [&](size_t i) { return std::min(words[i].end, words[i].start + kLongestWord); };
  const auto shown = [&](size_t from, size_t to) {
    return trimmed(text.substr(starts[from], starts[to] - starts[from]));
  };
  const std::vector<bool> boundaries = wordBoundaries(transcript.text);

  std::string out;
  size_t number = 0;
  // Words from .. to, in halves as even as good places to break them allow,
  // until they fit.
  const std::function<void(size_t, size_t)> write = [&](size_t from, size_t to) {
    const double length = endOf(to - 1) - words[from].start;
    const double wide = double(columns(shown(from, to)));
    if (to - from == 1 || (wide <= kColumns && length <= kLongest)) {
      out += std::to_string(++number) + "\n" + clock(words[from].start) + " --> " +
             clock(endOf(to - 1)) + "\n" + std::string(shown(from, to)) + "\n\n";
      return;
    }
    size_t best = from + 1;
    double least = 1e9;
    for (size_t i = from + 1; i < to; ++i) {
      const std::string_view left = shown(from, i);
      double cost = std::fabs(double(columns(left)) / wide - 0.5);
      if (!endsWithAny(left, kClauseEnds)) cost += 0.25;
      if (!boundaries[starts[i]]) cost += 0.5;
      if (cost < least) {
        least = cost;
        best = i;
      }
    }
    write(from, best);
    write(best, to);
  };
  for (size_t from = 0, to; from < words.size(); from = to) { // sentences
    for (to = from + 1; to < words.size(); ++to)
      if (words[to].start - endOf(to - 1) >= kPause || endsWithAny(shown(from, to), kSentenceEnds))
        break;
    write(from, to);
  }
  return out;
}

} // namespace tsplash
