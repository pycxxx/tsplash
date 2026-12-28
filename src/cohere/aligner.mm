#include "cohere/aligner.hpp"

#include "cohere/features.hpp"
#include "cohere/tokenizer.hpp"

#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tsplash::cohere {
namespace {

constexpr uint32_t kSubsampling = 8;
// processor_config.json's word_boundary_*, in frames.
constexpr int kWindow = 48, kShortest = 6;
constexpr double kPenalty = 0.05;
constexpr const char *kSpace = "\xE2\x96\x81"; // ▁

// output[rows][n] += input[rows][m] weights[m][n]
void multiplyAdd(const float *input, size_t rows, size_t m, const float *weights, size_t n,
                 float *output) {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, int(rows), int(n), int(m), 1, input,
              int(m), weights, int(n), 1, output, int(n));
}

// GELU, with erf to 1.5e-7 (Abramowitz and Stegun, 7.1.26).
void gelu(std::vector<float> &x) {
  constexpr size_t Run = 1024;
  float power[Run];
  for (size_t at = 0; at < x.size(); at += Run) {
    const size_t count = std::min(Run, x.size() - at);
    float *v = x.data() + at;
    for (size_t i = 0; i < count; ++i) power[i] = -0.5F * v[i] * v[i];
    const int n = int(count);
    vvexpf(power, power, &n);
    for (size_t i = 0; i < count; ++i) {
      const float t = 1 / (1 + 0.3275911F * 0.70710678F * std::fabs(v[i]));
      const float tail = t * (0.254829592F +
                              t * (-0.284496736F +
                                   t * (1.421413741F + t * (-1.453152027F + t * 1.061405429F)))) *
                         power[i];
      v[i] = v[i] >= 0 ? v[i] * (1 - 0.5F * tail) : v[i] * 0.5F * tail;
    }
  }
}

NSString *replace(NSString *text, NSString *pattern, NSString *with) {
  return [text stringByReplacingOccurrencesOfString:pattern
                                         withString:with
                                            options:NSRegularExpressionSearch
                                              range:NSMakeRange(0, text.length)];
}

// The text the CTC head was trained to spell: NFKC, case folded, without
// punctuation and symbols except for a point inside a number.
std::string spoken(const std::string &word) {
  @autoreleasepool {
    NSString *text = [@(word.c_str()) precomposedStringWithCompatibilityMapping];
    // Python's casefold where it is not lowercase.
    text = text.lowercaseString;
    for (NSArray<NSString *> *pair in @[
           @[ @"ß", @"ss" ], @[ @"ς", @"σ" ], @[ @"\u0390", @"\u03B9\u0308\u0301" ],
           @[ @"\u03B0", @"\u03C5\u0308\u0301" ]
         ])
      text = [text stringByReplacingOccurrencesOfString:pair[0]
                                             withString:pair[1]
                                                options:NSLiteralSearch
                                                  range:NSMakeRange(0, text.length)];
    // alignment_tokenizer/tokenizer.json's normalizer.
    text = replace(text, @"[\\s\\x{1C}-\\x{1F}]+", @" ");
    text = replace(text, @"(?<=[\\p{Nd}\\p{No}])\\x{066B}(?=[\\p{Nd}\\p{No}])", @".");
    text = replace(text,
                   @"[[\\p{C}\\p{P}\\p{S}]&&[^.]]|\\.(?![\\p{Nd}\\p{No}])|"
                   @"(?<![\\p{Nd}\\p{No}])\\.",
                   @"");
    text = [text stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
    text = [text stringByReplacingOccurrencesOfString:@" " withString:@(kSpace)];
    return text.UTF8String;
  }
}

} // namespace

std::vector<std::pair<int, int>> alignLabels(std::span<const float> scores, size_t classes,
                                             std::span<const uint32_t> labels) {
  const size_t rows = scores.size() / classes, states = 2 * labels.size() + 1;
  size_t needed = labels.size();
  for (size_t i = 1; i < labels.size(); ++i) needed += labels[i] == labels[i - 1];
  if (labels.empty() || rows < needed) return {};
  const uint32_t blank = uint32_t(classes - 1);
  const auto classOf = [&](size_t state) { return state % 2 ? labels[state / 2] : blank; };
  constexpr double Never = -std::numeric_limits<double>::infinity();
  std::vector<double> best(states, Never), next(states);
  std::vector<uint8_t> from(rows * states);
  best[0] = scores[blank];
  best[1] = scores[labels[0]];
  for (size_t row = 1; row < rows; ++row) {
    const float *here = scores.data() + row * classes;
    for (size_t s = 0; s < states; ++s) {
      const double stay = best[s], step = s ? best[s - 1] : Never;
      const double skip =
          s > 1 && s % 2 && labels[s / 2] != labels[s / 2 - 1] ? best[s - 2] : Never;
      const uint8_t moved = skip > step && skip > stay ? 2 : step > stay && step > skip ? 1 : 0;
      from[row * states + s] = moved;
      next[s] = (moved == 2 ? skip : moved ? step : stay) + here[classOf(s)];
    }
    best.swap(next);
  }
  std::vector<std::pair<int, int>> spans(labels.size(), {-1, -1});
  size_t state = best[states - 1] > best[states - 2] ? states - 1 : states - 2;
  for (size_t row = rows; row-- > 0;) {
    if (state % 2) {
      auto &span = spans[state / 2];
      if (span.second < 0) span.second = int(row) + 1;
      span.first = int(row);
    }
    state -= from[row * states + state];
  }
  return spans;
}

std::vector<std::pair<int, int>> placeBoundaries(std::span<const double> starts,
                                                 std::span<const double> ends,
                                                 std::span<const std::pair<int, int>> anchors,
                                                 int window, double penalty, int shortest) {
  constexpr double Never = -1e18;
  struct Step {
    int low;
    std::vector<double> best;    // over the positions up to each
    std::vector<int> bestAt;     // the last of them that has it
    std::vector<int> previousAt; // the boundary before, for each position
  };
  std::vector<Step> steps;
  int last = 0;
  for (size_t boundary = 0; boundary < 2 * anchors.size(); ++boundary) {
    const bool end = boundary % 2;
    const int anchor = end ? anchors[boundary / 2].second : anchors[boundary / 2].first;
    const int low = std::max(0, anchor - window);
    const int high = std::min(int(starts.size()) - 1, anchor + window);
    if (low > high) return {};
    Step step{low, {}, {}, {}};
    double top = Never;
    int topAt = low;
    for (int position = low; position <= high; ++position) {
      double value = (end ? ends : starts)[size_t(position)] - penalty * std::abs(position - anchor);
      int previousAt = 0;
      if (!steps.empty()) {
        const Step &before = steps.back();
        const int latest = std::min(position - (end ? shortest : 0) - before.low,
                                    int(before.best.size()) - 1);
        if (latest < 0 || before.best[size_t(latest)] <= Never / 2) {
          value = Never;
        } else {
          value += before.best[size_t(latest)];
          previousAt = before.bestAt[size_t(latest)];
        }
      }
      if (value >= top) {
        // The path ends on the first of equal maxima, and passes the last of them.
        if (value > top) last = position;
        top = value;
        topAt = position;
      }
      step.best.push_back(top);
      step.bestAt.push_back(topAt);
      step.previousAt.push_back(previousAt);
    }
    if (top <= Never / 2) return {};
    steps.push_back(std::move(step));
  }
  std::vector<std::pair<int, int>> placed(anchors.size());
  for (size_t boundary = steps.size(); boundary-- > 0;) {
    (boundary % 2 ? placed[boundary / 2].second : placed[boundary / 2].first) = last;
    last = steps[boundary].previousAt[size_t(last - steps[boundary].low)];
  }
  return placed;
}

Aligner::Convolution Aligner::convolution(const std::string &name, uint32_t inputs,
                                          uint32_t outputs, uint32_t taps, bool linear) const {
  const std::string full = "aux_ctc.boundary_head." + name;
  const auto stored =
      weights_.get(full + ".weight", linear ? std::vector<uint64_t>{outputs, inputs}
                                            : std::vector<uint64_t>{outputs, inputs, taps})
          .floats();
  Convolution c{inputs, outputs, taps, std::vector<float>(stored.size()),
                weights_.get(full + ".bias", {outputs}).floats()};
  for (size_t n = 0, at = 0; n < outputs; ++n)
    for (size_t m = 0; m < inputs; ++m)
      for (size_t t = 0; t < taps; ++t) c.weights[(t * inputs + m) * outputs + n] = stored[at++];
  return c;
}

Aligner::Aligner(const std::filesystem::path &model, const Config &config)
    : config_(config), weights_(model / "model.safetensors"), text_(model / "tokenizer.json"),
      labels_(model / "alignment_tokenizer/tokenizer.json"), blank_(labels_.id(kSpace)) {
  const auto &a = config_.alignment;
  if (!a.vocabulary) throw std::runtime_error("the model has no word timestamp heads");
  if (blank_ + 1 != a.vocabulary)
    throw std::runtime_error("the alignment tokenizer does not fit the model");
  encoderProjection_ = convolution("enc_proj", config_.encoder.width, a.width, 1, true);
  melProjection_ = convolution("mel_proj", kMelBins, a.width, 5);
  classifier_ = convolution("out", a.width, 2, 1);
  subframes_ = weights_.get("aux_ctc.boundary_head.sub", {kSubsampling, a.width}).floats();
  for (size_t i = 0; i < a.dilations.size(); ++i) {
    const std::string name = "blocks." + std::to_string(i) + ".";
    const std::string norm = "aux_ctc.boundary_head." + name + "norm.";
    blocks_.push_back({weights_.get(norm + "weight", {a.width}).floats(),
                       weights_.get(norm + "bias", {a.width}).floats(),
                       convolution(name + "conv", a.width, a.width, a.kernel),
                       convolution(name + "pw", a.width, a.width, 1), a.dilations[i]});
  }
}

std::vector<Aligner::Labelled> Aligner::split(const std::string &text,
                                              const std::string &language) const {
  std::vector<std::string> parts;
  if (writtenWithoutSpaces(text, language)) {
    std::string marked = kSpace;
    for (char c : text)
      if (c == ' ') marked += kSpace;
      else marked += c;
    std::string bytes;
    size_t missing = 0;
    for (uint32_t token : text_.encode(marked)) {
      const std::string &piece = text_.piece(token);
      if (piece.size() == 6 && piece.starts_with("<0x")) { // together, a character
        const auto byte = static_cast<unsigned char>(std::stoul(piece.substr(3, 2), nullptr, 16));
        if (bytes.empty()) missing = byte < 0x80 ? 1 : byte < 0xE0 ? 2 : byte < 0xF0 ? 3 : 4;
        bytes += char(byte);
        if (bytes.size() == missing) parts.push_back(std::exchange(bytes, {}));
        continue;
      }
      std::string part = piece;
      for (size_t at; (at = part.find(kSpace)) != std::string::npos;) part.replace(at, 3, " ");
      parts.push_back(part);
    }
  } else {
    parts.emplace_back();
    for (char c : text)
      if (c == ' ') parts.emplace_back();
      else parts.back() += c;
  }
  std::vector<Labelled> words;
  for (std::string &part : parts) {
    const size_t first = part.find_first_not_of(' ');
    if (first == std::string::npos) continue;
    Labelled word{part.substr(first, part.find_last_not_of(' ') - first + 1), {}};
    if (const std::string normal = spoken(word.text); !normal.empty())
      for (uint32_t label : labels_.encode(kSpace + normal))
        if (label != blank_) word.labels.push_back(label);
    words.push_back(std::move(word));
  }
  return words;
}

std::vector<float> Aligner::boundaryScores(std::span<const float> states,
                                           std::span<const float> mel) const {
  const size_t width = config_.alignment.width, inputs = config_.encoder.width;
  const size_t frames = mel.size() / kMelBins;
  const auto convolve = [&](const Convolution &c, const float *input, size_t rows, uint32_t dilation,
                            std::vector<float> &output) {
    output.resize(rows * c.outputs);
    for (size_t row = 0; row < rows; ++row)
      std::copy(c.bias.begin(), c.bias.end(), output.begin() + long(row * c.outputs));
    for (uint32_t tap = 0; tap < c.taps; ++tap) {
      const long shift = (long(tap) - long(c.taps / 2)) * long(dilation);
      const long from = std::max(0L, -shift), to = std::min(long(rows), long(rows) - shift);
      if (from < to)
        multiplyAdd(input + (from + shift) * long(c.inputs), size_t(to - from), c.inputs,
                    c.weights.data() + size_t(tap) * c.inputs * c.outputs, c.outputs,
                    output.data() + from * long(c.outputs));
    }
  };
  std::vector<float> x, projected, normed, spread, mixed;
  convolve(melProjection_, mel.data(), frames, 1, x);
  convolve(encoderProjection_, states.data(), states.size() / inputs, 1, projected);
  for (size_t frame = 0; frame < std::min(frames, projected.size() / width * kSubsampling); ++frame)
    for (size_t c = 0; c < width; ++c)
      x[frame * width + c] += projected[frame / kSubsampling * width + c] +
                              subframes_[frame % kSubsampling * width + c];
  for (const Block &block : blocks_) {
    float mean, deviation; // of all channels and frames: a group norm of one group
    vDSP_normalize(x.data(), 1, nullptr, 1, &mean, &deviation, x.size());
    const float inverse = 1 / std::sqrt(deviation * deviation + 1e-5F);
    normed.resize(x.size());
    for (size_t frame = 0; frame < frames; ++frame)
      for (size_t c = 0; c < width; ++c)
        normed[frame * width + c] =
            (x[frame * width + c] - mean) * inverse * block.scale[c] + block.offset[c];
    convolve(block.spread, normed.data(), frames, block.dilation, spread);
    gelu(spread);
    convolve(block.mix, spread.data(), frames, 1, mixed);
    for (size_t i = 0; i < x.size(); ++i) x[i] += mixed[i];
  }
  std::vector<float> scores;
  convolve(classifier_, x.data(), frames, 1, scores);
  return scores;
}

bool Aligner::align(const std::string &text, const std::string &language,
                    std::span<const float> ctc, std::span<const float> boundary,
                    std::vector<Word> &words) const {
  std::vector<Labelled> parts = split(text, language);
  std::erase_if(parts, [](const Labelled &part) { return part.labels.empty(); });
  if (parts.empty()) return true;
  std::vector<uint32_t> labels, classes; // labels index `classes`
  for (const Labelled &part : parts) labels.insert(labels.end(), part.labels.begin(), part.labels.end());
  classes = labels;
  std::sort(classes.begin(), classes.end());
  classes.erase(std::unique(classes.begin(), classes.end()), classes.end());
  for (uint32_t &label : labels)
    label = uint32_t(std::lower_bound(classes.begin(), classes.end(), label) - classes.begin());
  classes.push_back(blank_); // the last class of all

  // Only these classes' logits, without the softmax: it would take the same
  // from every path, as each has one class in every row.
  const size_t width = config_.encoder.width, rows = ctc.size() / width, count = classes.size();
  const auto &a = config_.alignment;
  const std::string head = "aux_ctc.heads." + std::to_string(a.ctcLayer) + ".net.1.";
  const auto *stored = reinterpret_cast<const uint16_t *>(
      weights_.get(head + "weight", {a.vocabulary, width, 1}).bytes.data());
  const auto *bias =
      reinterpret_cast<const uint16_t *>(weights_.get(head + "bias", {a.vocabulary}).bytes.data());
  std::vector<float> weights(width * count), scores(rows * count);
  for (size_t c = 0; c < count; ++c) {
    for (size_t m = 0; m < width; ++m)
      weights[m * count + c] = floatFromBf16(stored[size_t(classes[c]) * width + m]);
    for (size_t row = 0; row < rows; ++row) scores[row * count + c] = floatFromBf16(bias[classes[c]]);
  }
  multiplyAdd(ctc.data(), rows, width, weights.data(), count, scores.data());

  // For speech too fast for a row a label, each row counts as two.
  int step = kSubsampling;
  auto spans = alignLabels(scores, count, labels);
  if (spans.empty()) {
    std::vector<float> twice;
    for (size_t row = 0; row < 2 * rows; ++row)
      twice.insert(twice.end(), scores.begin() + long(row / 2 * count),
                   scores.begin() + long((row / 2 + 1) * count));
    spans = alignLabels(twice, count, labels);
    step /= 2;
  }
  if (spans.empty()) return false;
  const int frames = int(boundary.size() / 2);
  std::vector<std::pair<int, int>> times;
  size_t at = 0;
  for (const Labelled &part : parts) {
    const int start = spans[at].first * step;
    at += part.labels.size();
    times.push_back({start, spans[at - 1].second * step});
  }

  std::vector<double> starts, ends;
  const auto logSigmoid = [](double x) { return std::min(x, 0.0) - std::log1p(std::exp(-std::fabs(x))); };
  for (int frame = 0; frame <= frames; ++frame) { // the last word can end after the last frame
    const size_t from = 2 * size_t(std::min(frame, frames - 1));
    starts.push_back(logSigmoid(boundary[from]));
    ends.push_back(logSigmoid(boundary[from + 1]));
  }
  // Without room for every word, as in very fast speech, the rows' times stay.
  if (const auto placed = placeBoundaries(starts, ends, times, kWindow, kPenalty, kShortest);
      !placed.empty())
    times = placed;
  for (size_t i = 0; i < parts.size(); ++i)
    words.push_back({std::move(parts[i].text), times[i].first * double(kHop) / kSampleRate,
                     std::min(times[i].second, frames) * double(kHop) / kSampleRate});
  return true;
}

} // namespace tsplash::cohere
