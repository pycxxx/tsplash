#include "asr_model.hpp"
#include "core/srt.hpp"
#include "core/wav.hpp"

#import <Foundation/Foundation.h>

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <utility>

using namespace tsplash;

namespace {

constexpr const char *kUsage = R"(usage: tsplash --model DIR [options] AUDIO...

  --model DIR          a directory with config.json, tokenizer.json and
                       model.safetensors
  --language CODE      ar de el en es fr it ja ko nl pl pt vi zh;
                       auto (the default) lets the model detect it
  --clean              leave out fillers and repetitions (default: verbatim)
  --draft DIR          decode speculatively with this draft
  --draft-tokens N     tokens the draft proposes at a time
  --weights FORMAT     int8 (default), or bf16 as in the checkpoint
  --batch N            audio chunks decoded together, 1 to 64 (default 8)
  --format FORMAT      text (default); json, an object a file with tokens and
                       timing; or srt, subtitles of one file
  --with-timestamps    time each word, in Chinese and Japanese each token
                       (with --format=json; srt always does)
  --repeat N           transcribe N times and report each (with --format=json)
  --separately         transcribe one file at a time
  --version            print the version
)";

std::string json(const std::string &file, const Transcript &result, const Timing &timing,
                 double seconds, bool timestamps) {
  @autoreleasepool {
    NSMutableArray *tokens = [NSMutableArray array];
    for (uint32_t token : result.tokens) [tokens addObject:@(token)];
    const auto rounded = [](double ms) { return @(std::round(ms * 1000) / 1000); };
    NSMutableDictionary *object = [@{
      @"file" : @(file.c_str()),
      @"text" : @(result.text.c_str()) ?: @"",
      @"tokens" : tokens,
      @"truncated" : @(result.truncated),
      @"audio_s" : @(seconds),
      @"features_ms" : rounded(timing.features),
      @"encoder_ms" : rounded(timing.encoder),
      @"decoder_ms" : rounded(timing.decoder),
      @"total_ms" : rounded(timing.total),
      @"passes" : @(timing.passes),
      @"drafted" : @(timing.draftedTokens),
      @"accepted" : @(timing.acceptedTokens),
    } mutableCopy];
    if (timestamps) {
      NSMutableArray *words = [NSMutableArray array];
      const auto hundredths = [](double s) {
        return [NSDecimalNumber decimalNumberWithMantissa:(unsigned long long)std::llround(s * 100)
                                                 exponent:-2
                                               isNegative:NO];
      };
      for (const Word &word : result.words)
        [words addObject:@{
          @"word" : @(word.text.c_str()) ?: @"",
          @"start" : hundredths(word.start),
          @"end" : hundredths(word.end)
        }];
      object[@"words"] = words;
      object[@"alignment_ms"] = rounded(timing.alignment);
    }
    NSData *data = [NSJSONSerialization dataWithJSONObject:object
                                                   options:NSJSONWritingSortedKeys |
                                                           NSJSONWritingWithoutEscapingSlashes
                                                     error:nil];
    return std::string(static_cast<const char *>(data.bytes), data.length);
  }
}

} // namespace

int main(int argc, char **argv) {
  std::string model;
  LoadOptions load;
  TranscribeOptions options;
  std::string format = "text";
  bool separately = false;
  int repeat = 1;
  std::vector<std::string> files;
  try {
    for (int i = 1; i < argc; ++i) {
      // --option VALUE or --option=VALUE
      std::string argument = argv[i];
      std::optional<std::string> attached;
      if (const size_t equals = argument.find('=');
          argument.starts_with("--") && equals != std::string::npos) {
        attached = argument.substr(equals + 1);
        argument.resize(equals);
      }
      const auto value = [&]() -> std::string {
        if (attached) return *std::exchange(attached, std::nullopt);
        if (++i >= argc) throw std::invalid_argument(argument + " needs a value");
        return argv[i];
      };
      const auto number = [&](unsigned long least, unsigned long most) {
        const std::string text = value();
        char *end = nullptr;
        const unsigned long parsed = std::strtoul(text.c_str(), &end, 10);
        if (text.empty() || !std::isdigit(static_cast<unsigned char>(text[0])) || *end ||
            parsed < least || parsed > most)
          throw std::invalid_argument(argument + " takes a number from " + std::to_string(least) +
                                      " to " + std::to_string(most));
        return uint32_t(parsed);
      };
      if (argument == "--help" || argument == "-h") {
        std::fputs(kUsage, stdout);
        return 0;
      } else if (argument == "--version") {
        std::puts("tsplash " TSPLASH_VERSION);
        return 0;
      } else if (argument == "--model") {
        model = value();
      } else if (argument == "--language") {
        options.language = value();
        if (options.language == "auto") options.language.clear();
      } else if (argument == "--clean") {
        options.clean = true;
      } else if (argument == "--draft") {
        load.draft = value();
      } else if (argument == "--draft-tokens") {
        load.draftTokens = number(1, 31);
      } else if (argument == "--weights") {
        const std::string format = value();
        if (format != "int8" && format != "bf16")
          throw std::invalid_argument("--weights takes int8 or bf16");
        load.weights =
            format == "int8" ? LoadOptions::Weights::Int8 : LoadOptions::Weights::Bf16;
      } else if (argument == "--batch") {
        options.batch = number(1, 64);
      } else if (argument == "--repeat") {
        repeat = int(number(1, 1000));
      } else if (argument == "--json") {
        format = "json"; // 0.1.0's name for --format=json
      } else if (argument == "--format") {
        format = value();
        if (format != "text" && format != "json" && format != "srt")
          throw std::invalid_argument("--format takes text, json or srt");
      } else if (argument == "--with-timestamps") {
        options.timestamps = true;
      } else if (argument == "--separately") {
        separately = true;
      } else if (argument.starts_with("--")) {
        throw std::invalid_argument("unknown option " + argument);
      } else {
        files.push_back(argument);
      }
      if (attached) throw std::invalid_argument(argument + " takes no value");
    }
    if (model.empty() || files.empty()) {
      std::fputs(kUsage, stderr);
      return 2;
    }
    if (format == "text" && options.timestamps)
      throw std::invalid_argument("--with-timestamps needs --format=json or --format=srt");
    if (format == "srt" && files.size() > 1)
      throw std::invalid_argument("--format=srt takes one file");
    options.timestamps |= format == "srt";
    std::vector<std::vector<float>> audio;
    for (const std::string &file : files) audio.push_back(readAudio(file));
    const auto engine = loadAsrModel(model, load);
    const size_t step = separately ? 1 : files.size();
    for (size_t at = 0; at < files.size(); at += step)
      for (int n = 0; n < repeat; ++n) {
        const std::vector<std::span<const float>> group(audio.begin() + long(at),
                                                        audio.begin() + long(at + step));
        Timing timing;
        const auto results = engine->transcribe(group, options, &timing);
        for (size_t i = 0; i < results.size(); ++i) {
          const std::string &file = files[at + i];
          if (results[i].truncated)
            std::fprintf(stderr, "warning: %s reached the model's token limit\n", file.c_str());
          if (results[i].untimedChunks)
            std::fprintf(stderr, "warning: %s has %u parts whose words could not be timed\n",
                         file.c_str(), results[i].untimedChunks);
          if (format == "json")
            std::puts(json(file, results[i], timing, double(group[i].size()) / 16000,
                           options.timestamps)
                          .c_str());
          else if (format == "srt" && n == 0)
            std::fputs(srt(results[i]).c_str(), stdout);
          else if (n == 0 && files.size() > 1)
            std::printf("%s: %s\n", file.c_str(), results[i].text.c_str());
          else if (n == 0)
            std::puts(results[i].text.c_str());
        }
      }
  } catch (const std::invalid_argument &error) {
    std::fprintf(stderr, "tsplash: %s\n", error.what());
    return 2;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "tsplash: %s\n", error.what());
    return 1;
  }
  return 0;
}
