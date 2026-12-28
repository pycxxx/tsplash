// The tests that need a model.
//
//   build/model_tests MODEL [--weights bf16|int8] [--draft DIR]
//                     [--min-exact N] [--max-cer PERCENT]
//
// 1. Transcripts against those the checkpoint ships in tests/samples.json:
//    Transformers in FP32, 28 FLEURS clips in both styles. Prints every
//    difference; fails with fewer identical ones than --min-exact (BF16: 54 of
//    56, int8: 52) or a character error rate above --max-cer (0.05, 0.4: an abbreviation
//    spelled out, which int8 may do, is 0.1).
//    Where the transcript is the same, its words' times too: at least 98% to
//    the hundredth of a second and 99% to two.
// 2. Audio longer than 35 s against Transformers (tests/data/long.json):
//    identical in BF16, up to 2% of the characters different in int8.
// 3. The same tokens at every batch size and, with a draft, speculatively.

#include "asr_model.hpp"
#include "core/audio.hpp"
#include "core/json.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>

using namespace tsplash;

namespace {

std::u32string points(NSString *text) {
  NSData *data = [text.precomposedStringWithCanonicalMapping
      dataUsingEncoding:NSUTF32LittleEndianStringEncoding];
  const auto *begin = static_cast<const char32_t *>(data.bytes);
  return {begin, begin + data.length / 4};
}

size_t distance(const std::u32string &a, const std::u32string &b) {
  std::vector<size_t> row(b.size() + 1);
  std::iota(row.begin(), row.end(), size_t(0));
  for (size_t i = 1; i <= a.size(); ++i) {
    size_t diagonal = row[0];
    row[0] = i;
    for (size_t j = 1; j <= b.size(); ++j) {
      const size_t above = row[j];
      row[j] = std::min({above + 1, row[j - 1] + 1, diagonal + (a[i - 1] != b[j - 1])});
      diagonal = above;
    }
  }
  return row.back();
}

struct Clip {
  std::string id, language;
  std::vector<float> audio;
  std::map<bool, std::string> want; // by clean
  std::map<bool, std::vector<Word>> words;
};

using Tokens = std::vector<std::vector<uint32_t>>;

// Every clip in both styles, verbatim first.
std::vector<Transcript> transcribe(AsrModel &engine, const std::vector<Clip> &clips, uint32_t batch,
                                   Timing &sum, bool timestamps = false) {
  std::vector<Transcript> all;
  for (bool clean : {false, true})
    for (size_t at = 0, end; at < clips.size(); at = end) { // clips of a language together
      std::vector<std::span<const float>> group;
      for (end = at; end < clips.size() && clips[end].language == clips[at].language; ++end)
        group.push_back(clips[end].audio);
      Timing timing;
      auto results = engine.transcribe(group,
                                       {.language = clips[at].language,
                                        .clean = clean,
                                        .batch = batch,
                                        .timestamps = timestamps},
                                       &timing);
      std::move(results.begin(), results.end(), std::back_inserter(all));
      sum.batch = std::max(sum.batch, timing.batch);
      sum.passes += timing.passes;
      sum.draftedTokens += timing.draftedTokens;
      sum.acceptedTokens += timing.acceptedTokens;
    }
  return all;
}

Tokens tokensOf(const std::vector<Transcript> &transcripts) {
  Tokens tokens;
  for (const Transcript &t : transcripts) tokens.push_back(t.tokens);
  return tokens;
}

int run(int argc, char **argv) {
  if (argc < 2 || argc % 2) {
    std::fprintf(stderr, "usage: model_tests MODEL [--weights bf16|int8] [--draft DIR] "
                         "[--min-exact N] [--max-cer PERCENT]\n");
    return 2;
  }
  const std::filesystem::path model = argv[1];
  LoadOptions load;
  std::filesystem::path draft;
  std::optional<size_t> minExact;
  std::optional<double> maxCer;
  for (int i = 2; i < argc; i += 2) {
    const std::string key = argv[i], value = argv[i + 1];
    if (key == "--weights")
      load.weights = value == "bf16" ? LoadOptions::Weights::Bf16 : LoadOptions::Weights::Int8;
    else if (key == "--draft")
      draft = value;
    else if (key == "--min-exact")
      minExact = std::stoul(value);
    else if (key == "--max-cer")
      maxCer = std::stod(value);
    else
      throw std::runtime_error("unknown option " + key);
  }
  const bool int8 = load.weights != LoadOptions::Weights::Bf16;
  int failures = 0;
  const auto check = [&](bool passed, const std::string &what) {
    std::printf("%s %s\n", passed ? "ok  " : "FAIL", what.c_str());
    failures += !passed;
  };

  std::vector<Clip> clips;
  for (NSDictionary *sample in readJson(model / "tests/samples.json")[@"samples"]) {
    Clip clip;
    clip.id = [sample[@"sample_id"] UTF8String];
    clip.language = [sample[@"language"] UTF8String];
    clip.audio = readAudio(model / "tests" / [sample[@"audio"] UTF8String]);
    clip.want[false] = [sample[@"outputs"][@"verbatim"][@"transcript"] UTF8String];
    clip.want[true] = [sample[@"outputs"][@"clean"][@"transcript"] UTF8String];
    for (bool clean : {false, true})
      for (NSArray *word in sample[@"outputs"][clean ? @"clean" : @"verbatim"][@"words"])
        clip.words[clean].push_back(
            {[word[0] UTF8String], [word[1] doubleValue], [word[2] doubleValue]});
    clips.push_back(std::move(clip));
  }
  std::stable_sort(clips.begin(), clips.end(),
                   [](const Clip &a, const Clip &b) { return a.language < b.language; });
  auto engine = loadAsrModel(model, load);
  Timing timing;
  const auto results = transcribe(*engine, clips, 8, timing, true);
  size_t times = 0, sameTimes = 0, nearTimes = 0, lost = 0;
  size_t exact = 0, errors = 0, characters = 0;
  for (size_t i = 0; i < results.size(); ++i) {
    const Clip &clip = clips[i % clips.size()];
    const bool clean = i >= clips.size();
    const std::string &want = clip.want.at(clean), &got = results[i].text;
    const std::u32string a = points(@(want.c_str())), b = points(@(got.c_str()));
    const size_t wrong = distance(a, b);
    characters += a.size();
    errors += wrong;
    exact += got == want;
    if (got == want) {
      // Transformers leaves out characters that its tokenizer splits into
      // bytes, and gives their time to the words around them: not compared.
      const auto &mine = results[i].words;
      std::vector<const Word *> theirs(mine.size());
      size_t at = 0;
      for (const Word &word : clip.words.at(clean)) {
        while (at < mine.size() && mine[at].text != word.text) ++at;
        if (at == mine.size()) {
          ++lost;
          break;
        }
        theirs[at++] = &word;
      }
      for (size_t w = 0; w < mine.size(); ++w) {
        bool compared = true;
        for (size_t n = w - std::min<size_t>(w, 2); n < std::min(mine.size(), w + 3); ++n)
          compared &= theirs[n] != nullptr;
        if (!compared) continue;
        for (double off : {mine[w].start - theirs[w]->start, mine[w].end - theirs[w]->end}) {
          ++times;
          sameTimes += std::fabs(off) < 0.005;
          nearTimes += std::fabs(off) < 0.025;
        }
      }
    }
    if (got != want)
      std::printf("     %s %s, %zu character edits\n       want %s\n       got  %s\n",
                  clip.id.c_str(), clean ? "clean" : "verbatim", wrong, want.c_str(), got.c_str());
  }
  const double cer = 100.0 * double(errors) / double(characters);
  char line[200];
  std::snprintf(line, sizeof line,
                "%zu/%zu transcripts identical to Transformers, character error rate %.3f%% "
                "(%zu/%zu)",
                exact, results.size(), cer, errors, characters);
  check(exact >= minExact.value_or(int8 ? 52 : 54) && cer <= maxCer.value_or(int8 ? 0.4 : 0.05),
        line);

  std::snprintf(line, sizeof line, "%zu word times: %.2f%% Transformers', %.2f%% within 0.02 s",
                times, 100.0 * double(sameTimes) / double(times),
                100.0 * double(nearTimes) / double(times));
  check(!lost && times > 2500 && sameTimes * 100 >= times * 98 && nearTimes * 100 >= times * 99,
        line);

  const int layers =
      [readJson(model / "config.json")[@"decoder_config"][@"num_hidden_layers"] intValue];
  for (NSDictionary *item in readJson("tests/data/long.json")[@(layers).stringValue]) {
    std::vector<float> audio;
    for (NSString *name in item[@"clips"])
      for (const Clip &clip : clips)
        if (clip.id == name.UTF8String)
          audio.insert(audio.end(), clip.audio.begin(), clip.audio.end());
    const std::span<const float> view(audio);
    const std::string language = [item[@"language"] UTF8String];
    const auto got =
        engine->transcribe({&view, 1}, {.language = language, .timestamps = true}, nullptr);
    bool ordered = got[0].words.size() > 50 && !got[0].untimedChunks;
    double before = 0;
    for (const Word &word : got[0].words) {
      ordered &= word.start >= before && word.end > word.start;
      before = word.end;
    }
    check(ordered && before <= double(audio.size()) / 16000 + 0.01 &&
              before > double(audio.size()) / 16000 - 10,
          "its words are timed in order to the end");
    const std::string want = [item[@"text"] UTF8String];
    // The one place where Transformers all but tosses a coin: Nano's two best
    // tokens are 0.0018 logits apart (the median token's, 9.4).
    std::string tied = want;
    if (const size_t at = want.find("约十五英里");
        layers == 4 && language == "zh" && at != want.npos)
      tied.replace(at, std::strlen("约十五英里"), "约15英里");
    const bool same = got[0].text == want, tie = !same && got[0].text == tied;
    const std::u32string a = points(@(want.c_str())), b = points(@(got[0].text.c_str()));
    const size_t wrong = same ? 0 : distance(a, b);
    const bool close = int8 && wrong * 50 <= a.size();
    std::snprintf(line, sizeof line, "%.1f s of audio, language %s: %s",
                  double(audio.size()) / 16000, language.empty() ? "detected" : language.c_str(),
                  same  ? "identical to Transformers"
                  : tie ? "identical to Transformers but for its known tie"
                        : (std::to_string(wrong) + " character edits").c_str());
    check(same || tie || close, line);
    if (!same && !tie)
      std::printf("       want %s\n       got  %s\n", want.c_str(), got[0].text.c_str());
  }

  const Tokens tokens = tokensOf(results);
  { // instead of a language's two clips together
    setenv("TSPLASH_FREE_MEMORY", "0", 1);
    Timing alone;
    const auto small = loadAsrModel(model, load);
    const bool same = tokensOf(transcribe(*small, clips, 8, alone, true)) == tokens;
    unsetenv("TSPLASH_FREE_MEMORY");
    check(same && alone.batch == 1, "the same tokens one at a time when memory is short");
  }
  for (uint32_t batch : {1U, 3U, 28U})
    check(tokensOf(transcribe(*engine, clips, batch, timing)) == tokens,
          "the same tokens at batch " + std::to_string(batch));
  if (!draft.empty())
    for (uint32_t proposals : {0U, 1U, 2U, 15U}) { // the default, few, and the draft's most
      load.draft = draft;
      load.draftTokens = proposals;
      engine = loadAsrModel(model, load);
      for (uint32_t batch : {1U, 8U}) {
        Timing speculative;
        const bool same = tokensOf(transcribe(*engine, clips, batch, speculative)) == tokens;
        std::snprintf(line, sizeof line,
                      "the same tokens with the draft, %u proposals a pass at batch %u "
                      "(%u of %u accepted)",
                      speculative.draftedTokens /
                          std::max(1U, speculative.passes - uint32_t(results.size())),
                      batch, speculative.acceptedTokens, speculative.draftedTokens);
        check(same && speculative.draftedTokens > 0, line);
      }
    }
  std::printf("%d failed\n", failures);
  return failures != 0;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      return run(argc, argv);
    } catch (const std::exception &error) {
      std::fprintf(stderr, "model_tests: %s\n", error.what());
      return 1;
    }
  }
}
