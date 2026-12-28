// Tests that need no model. References in tests/data come from the official
// Transformers code (tests/make_reference.py).

#include "cohere/aligner.hpp"
#include "cohere/dense.hpp"
#include "cohere/features.hpp"
#include "cohere/matvec.hpp"
#include "cohere/tokenizer.hpp"
#include "core/safetensors.hpp"
#include "core/srt.hpp"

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

// The encoder's projections against the CPU, in both formats.
void testDense(const std::filesystem::path &directory) {
  Gpu gpu;
  std::mt19937 random(2);
  std::normal_distribution<float> normal;
  constexpr uint32_t I = 256, O = 128, Rows = 70, Padded = 128;
  std::vector<uint16_t> tensors(2 * O * I + 2 * O); // a.weight, b.weight, a.bias, b.bias
  for (uint16_t &w : tensors) w = bf16FromFloat(0.1F * normal(random));
  std::fill_n(tensors.begin() + 3 * I, I, uint16_t(0)); // an output without weights
  const std::string header =
      R"({"a.weight":{"dtype":"BF16","shape":[128,256],"data_offsets":[0,65536]},)"
      R"("b.weight":{"dtype":"BF16","shape":[128,256],"data_offsets":[65536,131072]},)"
      R"("a.bias":{"dtype":"BF16","shape":[128],"data_offsets":[131072,131328]},)"
      R"("b.bias":{"dtype":"BF16","shape":[128],"data_offsets":[131328,131584]}})";
  const auto file = directory / "dense.safetensors";
  {
    std::ofstream out(file, std::ios::binary);
    const uint64_t size = header.size();
    out.write(reinterpret_cast<const char *>(&size), 8);
    out << header;
    out.write(reinterpret_cast<const char *>(tensors.data()), std::streamsize(tensors.size() * 2));
  }
  const Safetensors weights(file);
  id<MTLBuffer> input = gpu.buffer(Padded * I * 2);
  auto *x = static_cast<uint16_t *>(input.contents);
  for (uint32_t i = 0; i < Padded * I; ++i) x[i] = bf16FromFloat(normal(random));
  const auto silu = [](double v) { return v / (1 + std::exp(-v)); };
  for (WeightFormat format : {WeightFormat::Bf16, WeightFormat::Int8})
    for (const std::string kernel : {"dense_plain", "dense_residual", "dense_swiglu", "dense_glu"}) {
      const Dense dense = makeDense(gpu, weights, {"a", "b"}, I, O, true, format);
      const bool gated = kernel == "dense_swiglu" || kernel == "dense_glu";
      const bool wide = kernel == "dense_residual";
      const uint32_t outputs = gated ? O : 2 * O;
      id<MTLBuffer> output = gpu.buffer(Padded * 2 * O * 4);
      auto *floats = static_cast<float *>(output.contents);
      auto *halves = static_cast<uint16_t *>(output.contents);
      for (uint32_t i = 0; i < Padded * outputs; ++i)
        if (wide) floats[i] = 1;
        else halves[i] = bf16FromFloat(1);
      id<MTLCommandBuffer> commands = gpu.commands();
      {
        Recorder recorder(commands);
        recordDense(recorder, gpu, kernel, dense, input, output, Rows, 0.5F);
      }
      finish(commands);
      const auto got = [&](uint32_t i) { return wide ? floats[i] : floatFromBf16(halves[i]); };
      double error = 0, size = 0;
      bool contained = true;
      for (uint32_t r = 0; r < Rows; ++r) {
        std::vector<double> y(2 * O);
        for (uint32_t n = 0; n < 2 * O; ++n) {
          y[n] = floatFromBf16(tensors[2 * O * I + n]);
          for (uint32_t k = 0; k < I; ++k)
            y[n] += double(floatFromBf16(tensors[n * I + k])) * floatFromBf16(x[r * I + k]);
        }
        for (uint32_t n = 0; n < outputs; ++n) {
          const double want = kernel == "dense_swiglu" ? silu(y[n]) * y[O + n]
                              : kernel == "dense_glu"  ? y[n] / (1 + std::exp(-y[O + n]))
                              : wide                   ? 1 + 0.5 * y[n]
                                                       : y[n];
          const double d = got(r * outputs + n) - want;
          error += d * d;
          size += want * want;
        }
      }
      for (uint32_t i = Rows * outputs; i < Padded * outputs; ++i) contained &= got(i) == 1;
      const double relative = std::sqrt(error / size);
      const std::string name = kernel + (format == WeightFormat::Int8 ? " int8" : " bf16");
      check(relative < (format == WeightFormat::Int8 ? 1.5e-2 : 3e-3),
            name + ", off by " + std::to_string(relative));
      check(contained, name + ": writes no other rows");
    }
}

// Both searches of the aligner against trying everything.
void testAlignment() {
  std::mt19937 random(1);
  std::uniform_real_distribution<float> any(-3, 0);
  bool labels = true, boundaries = true;
  for (int trial = 0; trial < 300; ++trial) {
    const size_t rows = 1 + random() % 7, classes = 3, count = 1 + random() % 3;
    std::vector<float> scores(rows * classes);
    for (float &score : scores) score = any(random);
    std::vector<uint32_t> want(count);
    for (uint32_t &label : want) label = random() % 2;
    double best = -1e9;
    std::vector<std::pair<int, int>> spans;
    size_t paths = 1;
    for (size_t i = 0; i < rows; ++i) paths *= classes;
    for (size_t path = 0; path < paths; ++path) {
      std::vector<uint32_t> spelled;
      std::vector<std::pair<int, int>> runs;
      double sum = 0;
      uint32_t last = 2;
      for (size_t row = 0, rest = path; row < rows; ++row, rest /= classes) {
        const uint32_t c = rest % classes;
        sum += double(scores[row * classes + c]);
        if (c != 2 && c != last) {
          spelled.push_back(c);
          runs.push_back({int(row), 0});
        }
        if (c != 2) runs.back().second = int(row) + 1;
        last = c;
      }
      if (spelled == want && sum > best) {
        best = sum;
        spans = runs;
      }
    }
    labels &= alignLabels(scores, classes, want) == spans;

    const int frames = 9, window = 3, shortest = 2;
    std::vector<double> starts, ends;
    for (int i = 0; i < frames; ++i) {
      starts.push_back(double(any(random)));
      ends.push_back(double(any(random)));
    }
    const std::vector<std::pair<int, int>> anchors = {{1, 3}, {int(3 + random() % 3), 8}};
    best = -1e9;
    std::vector<std::pair<int, int>> placed;
    const auto value = [&](const std::vector<double> &of, int at, int anchor) {
      return std::abs(at - anchor) > window ? -1e9 : of[size_t(at)] - 0.05 * std::abs(at - anchor);
    };
    for (int a = 0; a < frames; ++a)
      for (int b = a + shortest; b < frames; ++b)
        for (int c = b; c < frames; ++c)
          for (int d = c + shortest; d < frames; ++d) {
            const double sum = value(starts, a, anchors[0].first) + value(ends, b, anchors[0].second) +
                               value(starts, c, anchors[1].first) + value(ends, d, anchors[1].second);
            if (sum > best) {
              best = sum;
              placed = {{a, b}, {c, d}};
            }
          }
    boundaries &= placeBoundaries(starts, ends, anchors, window, 0.05, shortest) == placed;
  }
  check(labels, "label alignment finds the best path");
  check(boundaries, "word boundaries are placed best");
  check(placeBoundaries(std::vector<double>(4), std::vector<double>(4),
                        std::vector<std::pair<int, int>>{{0, 2}, {2, 4}}, 48, 0.05, 6).empty(),
        "no boundaries where the words do not fit");
}

void testSubtitles() {
  Transcript t;
  t.text = "One, two. \"Three\" four";
  t.words = {{"One,", 0, 0.5}, {"two.", 0.5, 1}, {"\"Three\"", 1, 1.5}, {"four", 3661.25, 3670}};
  check(srt(t) == "1\n00:00:00,000 --> 00:00:01,000\nOne, two.\n\n"
                  "2\n00:00:01,000 --> 00:00:01,500\n\"Three\"\n\n"
                  "3\n01:01:01,250 --> 01:01:03,250\nfour\n\n",
        "subtitles break at sentences and pauses");
  t = {};
  double at = 0;
  for (const char *c : {"我", "们", "今", "天", "在", "航", "空", "公", "司", "工", "作", "的", "时",
                        "候", "认", "识", "了", "很", "多", "朋", "友", "和", "同", "事"}) {
    t.text += c;
    t.words.push_back({c, at, at + 0.2});
    at += 0.2;
  }
  const std::string got = srt(t);
  check(got.find("\n\n2\n") != got.npos && got.find("\n\n3\n") == got.npos,
        "a long Chinese line is halved");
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
    testDense(directory);
    std::filesystem::remove_all(directory);
    testProjections();
    testAlignment();
    testSubtitles();
    std::printf("%d failed\n", failures);
    return failures != 0;
  }
}
