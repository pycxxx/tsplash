// Tests that need no model. References in tests/data come from the official
// Transformers code (tests/make_reference.py).

#include "cohere/features.hpp"
#include "cohere/matvec.hpp"
#include "cohere/tokenizer.hpp"
#include "core/safetensors.hpp"

#import <Foundation/Foundation.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <unistd.h>

using namespace tsplash;
using namespace tsplash::cohere;

namespace {

int failures = 0;

void check(bool passed, const std::string &what) {
  std::printf("%s %s\n", passed ? "ok  " : "FAIL", what.c_str());
  failures += !passed;
}

std::vector<float> noise(size_t count) { // make_reference.py's
  uint32_t state = 1;
  int64_t level = 0;
  std::vector<float> out(count);
  for (size_t i = 0; i < count; ++i) {
    state = state * 1664525U + 1013904223U;
    if (i % 800 == 0) level = (state >> 20) + 1;
    out[i] = float(((int64_t(state >> 16) - 32768) * level) >> 12) / 32768.0F;
  }
  return out;
}

void testFunctions(NSDictionary *reference) {
  double worst = 0;
  for (NSString *count in reference[@"normal"]) {
    NSArray *want = reference[@"normal"][count];
    const auto got = torchNormal(size_t(count.intValue), uint32_t(count.intValue));
    for (size_t i = 0; i < want.count; ++i)
      worst = std::max(worst, std::fabs([want[i] doubleValue] -
                                        double(got[got.size() - want.count + i])));
  }
  check(worst < 2e-6, "torch.randn, off by " + std::to_string(worst));

  NSData *mel = [[NSData alloc] initWithBase64EncodedString:reference[@"mel"][@"values"] options:0];
  const auto audio = noise([reference[@"mel"][@"samples"] unsignedLongValue]);
  const auto got = logMel(audio);
  worst = got.size() * 4 == mel.length ? 0 : 1e9;
  for (size_t i = 0; i < got.size() && worst < 1e9; ++i)
    worst = std::max(worst, double(std::fabs(got[i] - static_cast<const float *>(mel.bytes)[i])));
  check(worst < 2e-3, "log-mel features, off by " + std::to_string(worst));
  bool stable = true;
  for (int i = 0; i < 20; ++i) {
    std::vector<float> shifted(audio.size() + 16); // at every alignment
    std::copy(audio.begin(), audio.end(), shifted.begin() + i % 16);
    stable &= logMel({shifted.data() + i % 16, audio.size()}) == got;
  }
  check(stable, "log-mel features are the same bits each time");

  for (NSString *count in reference[@"splits"]) {
    std::vector<size_t> want, lengths;
    for (NSNumber *n in reference[@"splits"][count]) want.push_back(n.unsignedLongValue);
    const auto samples = noise(size_t(count.intValue));
    size_t at = 0;
    bool contiguous = true;
    for (const auto &[from, to] : splitAudio(samples)) {
      contiguous &= from == at;
      at = to;
      lengths.push_back(to - from);
    }
    check(contiguous && at == samples.size() && lengths == want,
          "split of " + std::string(count.UTF8String) + " samples");
  }
  check(splitAudio({}).empty(), "no chunks in no audio");
  for (NSDictionary *join in reference[@"joins"]) {
    std::vector<std::string> texts;
    for (NSString *text in join[@"texts"]) texts.push_back(text.UTF8String);
    bool same = true;
    for (NSString *language in @[ @"en", @"zh", @"" ])
      same &= joinChunks(texts, language.UTF8String) == [join[language] UTF8String];
    check(same, "join to \"" + std::string([join[@""] UTF8String]) + "\"");
  }
}

template <typename F> bool throws(F &&action) {
  try {
    action();
  } catch (const std::exception &) {
    return true;
  }
  return false;
}

void testFiles(const std::filesystem::path &directory) {
  const auto file = directory / "tokenizer.json";
  std::ofstream(file) << R"({"added_tokens":[{"id":0,"content":"<|x|>","special":true}],
    "model":{"vocab":{"▁a":1,"b▁c":2,"<0xE4>":3,"<0xBD>":4,"<0xA0>":5}}})";
  const Tokenizer tokenizer(file, 6);
  const auto decode = [&](std::vector<uint32_t> tokens) { return tokenizer.decode(tokens); };
  check(decode({0, 1, 2, 0}) == "ab c", "tokenizer: spaces and special tokens");
  check(decode({1, 3, 4, 5}) == "a你", "tokenizer: bytes that are UTF-8");
  check(decode({1, 3, 4, 1}) == "a\uFFFD\uFFFD a", "tokenizer: bytes that are not");
  check(throws([&] { Tokenizer(file, 5); }), "tokenizer: refuses tokens out of range");
  check(throws([&] { tokenizer.id("nope"); }), "tokenizer: refuses unknown pieces");

  const auto write = [&](const std::string &header, size_t data, uint64_t claimed) {
    std::ofstream out(directory / "x.safetensors", std::ios::binary);
    out.write(reinterpret_cast<const char *>(&claimed), 8);
    out << header << std::string(data, '\0');
  };
  const auto open = [&] { Safetensors(directory / "x.safetensors"); };
  const std::string good = R"({"a":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}})";
  write(good, 8, good.size());
  const Safetensors fine(directory / "x.safetensors");
  check(fine.get("a", {2, 2}).elements() == 4, "safetensors: reads");
  check(throws([&] { fine.get("a", {4}); }), "safetensors: refuses another shape");
  check(throws([&] { fine.get("b"); }), "safetensors: refuses a missing tensor");
  std::filesystem::remove(directory / "x.safetensors");
  write(good, 7, good.size());
  check(throws(open), "safetensors: refuses truncated data");
  std::filesystem::remove(directory / "x.safetensors");
  write(good, 8, ~0ULL);
  check(throws(open), "safetensors: refuses a header past the end");
  std::filesystem::remove(directory / "x.safetensors");
  const std::string wrong = R"({"a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,8]}})";
  write(wrong, 8, wrong.size());
  check(throws(open), "safetensors: refuses a size that is not the shape's");
}

// Every kind and format of projection against the CPU, and its rows' bits at
// every number of rows and every place in a tile.
void testProjections() {
  Gpu gpu;
  std::mt19937 random(1);
  std::normal_distribution<float> normal;
  constexpr uint32_t I = 192, O = 256, Rows = 19, Padded = 24;
  for (WeightFormat format : {WeightFormat::Bf16, WeightFormat::Int8})
    for (Matvec kind : {Matvec::Store, Matvec::Residual, Matvec::Swiglu, Matvec::Argmax})
      for (bool normalize : {false, true}) {
        std::vector<float> weights[1] = {std::vector<float>(O * I)}, norm(I);
        for (float &w : weights[0]) w = floatFromBf16(bf16FromFloat(0.1F * normal(random)));
        for (float &w : norm) w = 1 + 0.1F * normal(random);
        const Projection p =
            makeProjection(gpu, weights, I, format,
                           normalize ? std::span<const float>(norm) : std::span<const float>(),
                           1e-9F);
        id<MTLBuffer> input = gpu.buffer(Padded * I * 4);
        auto *x = static_cast<float *>(input.contents);
        for (uint32_t i = 0; i < Padded * I; ++i) x[i] = normal(random);
        const uint32_t outputs = kind == Matvec::Swiglu ? O / 2 : O;
        const uint32_t stride = kind == Matvec::Argmax ? O / argmaxColumns(p) * 2 : outputs;
        const auto run = [&](Slice from, uint32_t rows) {
          id<MTLBuffer> output = gpu.buffer(Padded * O * 4);
          for (uint32_t i = 0; i < Padded * O; ++i) static_cast<float *>(output.contents)[i] = 1;
          id<MTLCommandBuffer> commands = gpu.commands();
          {
            Recorder recorder(commands);
            recordMatvec(recorder, gpu, p, kind, from, output, rows);
          }
          finish(commands);
          return output;
        };
        id<MTLBuffer> all = run(input, Rows);
        const auto *got = static_cast<const float *>(all.contents);
        double error = 0, size = 0;
        bool same = true, contained = true;
        for (uint32_t r = 0; r < Rows; ++r) {
          double squares = 0;
          for (uint32_t k = 0; k < I; ++k) squares += double(x[r * I + k]) * x[r * I + k];
          const double scale = normalize ? 1 / std::sqrt(squares / I + 1e-9) : 1;
          std::vector<double> y(O);
          for (uint32_t n = 0; n < O; ++n)
            for (uint32_t k = 0; k < I; ++k)
              y[n] += double(weights[0][n * I + k]) * (normalize ? norm[k] : 1) * x[r * I + k] * scale;
          if (kind == Matvec::Argmax) {
            float best = -INFINITY;
            uint32_t token = 0;
            for (uint32_t c = 0; c < stride; c += 2)
              if (got[r * stride + c] > best) {
                best = got[r * stride + c];
                std::memcpy(&token, &got[r * stride + c + 1], 4);
              }
            const double top = *std::max_element(y.begin(), y.end());
            error += token < O ? (top - y[token]) * (top - y[token]) : 1e9;
            size += top * top;
          } else {
            for (uint32_t n = 0; n < outputs; ++n) {
              double want = y[n];
              if (kind == Matvec::Swiglu) want = y[O / 2 + n] * y[n] / (1 + std::exp(-y[n]));
              if (kind == Matvec::Residual) want += 1;
              error += (want - got[r * stride + n]) * (want - got[r * stride + n]);
              size += want * want;
            }
          }
          id<MTLBuffer> alone = run({input, r * I * 4}, 1); // at a tile's first row
          same &= std::memcmp(alone.contents, got + r * stride, stride * 4) == 0;
        }
        for (uint32_t rows = 2; rows < 10; ++rows)
          same &= std::memcmp(run(input, rows).contents, got, rows * stride * 4) == 0;
        for (uint32_t i = Rows * stride; i < Padded * stride; ++i) contained &= got[i] == 1;
        const double relative = std::sqrt(error / size);
        const char *kinds[] = {"store", "residual", "swiglu", "argmax"};
        const std::string name = std::string(gpu.accelerators() ? "accelerated " : "plain ") +
                                 (format == WeightFormat::Int8 ? "int8 " : "bf16 ") +
                                 kinds[int(kind)] + (normalize ? " normalised" : "");
        // Bf16 rounds norm x weight; int8 also has a step of 1/127 of a group's largest.
        check(relative < (format == WeightFormat::Int8 ? 1.5e-2 : 3e-3),
              name + ", off by " + std::to_string(relative));
        check(same, name + ": a row's bits do not depend on the others");
        check(contained, name + ": writes no other rows");
      }
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    const std::string data = argc > 1 ? argv[1] : "tests/data";
    NSData *bytes = [NSData dataWithContentsOfFile:@((data + "/functions.json").c_str())];
    if (!bytes) {
      std::fprintf(stderr, "cannot read %s/functions.json\n", data.c_str());
      return 1;
    }
    testFunctions([NSJSONSerialization JSONObjectWithData:bytes options:0 error:nil]);
    const auto directory = std::filesystem::temp_directory_path() /
                           ("tsplash-test-" + std::to_string(getpid()));
    std::filesystem::create_directories(directory);
    testFiles(directory);
    std::filesystem::remove_all(directory);
    testProjections();
    std::printf("%d failed\n", failures);
    return failures != 0;
  }
}
