#include "cohere/features.hpp"

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>

namespace tsplash::cohere {
namespace {

constexpr uint32_t kFft = 512, kWindow = 400, kBins = kFft / 2 + 1;
constexpr uint32_t kEnergyWindow = 1600;
constexpr uint32_t kBoundary = 5 * kSampleRate;

double hertzToMel(double hz) {
  return hz >= 1000.0 ? 15.0 + std::log(hz / 1000.0) * (27.0 / std::log(6.4)) : 3.0 * hz / 200.0;
}
double melToHertz(double mel) {
  return mel >= 15.0 ? 1000.0 * std::exp(std::log(6.4) / 27.0 * (mel - 15.0)) : 200.0 * mel / 3.0;
}

struct Tables {
  std::array<float, kWindow> window{};
  struct Filter {
    uint32_t first = 0;
    std::vector<float> weights;
  };
  std::array<Filter, kMelBins> filters;
  FFTSetup fft = vDSP_create_fftsetup(9, kFFTRadix2);

  Tables() {
    for (uint32_t i = 0; i < kWindow; ++i)
      window[i] = float(0.5 - 0.5 * std::cos(2.0 * M_PI * i / (kWindow - 1)));
    std::array<double, kMelBins + 2> edges{};
    const double top = hertzToMel(kSampleRate / 2.0);
    for (uint32_t i = 0; i < edges.size(); ++i) edges[i] = melToHertz(top * i / (kMelBins + 1));
    for (uint32_t m = 0; m < kMelBins; ++m) {
      const double low = edges[m], centre = edges[m + 1], high = edges[m + 2];
      for (uint32_t k = 0; k < kBins; ++k) {
        const double f = double(k) * kSampleRate / kFft;
        const double w = std::max(0.0, std::min((f - low) / (centre - low),
                                                (high - f) / (high - centre)));
        if (w <= 0.0) continue;
        if (filters[m].weights.empty()) filters[m].first = k;
        filters[m].weights.push_back(float(w * 2.0 / (high - low)));
      }
    }
  }
};

const Tables &tables() {
  static const Tables instance;
  return instance;
}

} // namespace

std::vector<std::pair<size_t, size_t>> splitAudio(std::span<const float> samples) {
  std::vector<std::pair<size_t, size_t>> chunks;
  size_t start = 0;
  while (start + kMaxChunkSamples < samples.size()) {
    const size_t from = start + kMaxChunkSamples - kBoundary, to = start + kMaxChunkSamples;
    float quietest = INFINITY;
    size_t cut = from;
    for (size_t i = from; i + kEnergyWindow < to; i += kEnergyWindow) {
      float energy = 0;
      vDSP_rmsqv(samples.data() + i, 1, &energy, kEnergyWindow);
      if (energy < quietest) {
        quietest = energy;
        cut = i;
      }
    }
    chunks.emplace_back(start, cut);
    start = cut;
  }
  if (start < samples.size()) chunks.emplace_back(start, samples.size());
  return chunks;
}

std::vector<float> torchNormal(size_t count, uint32_t seed) {
  if (count < 16) throw std::invalid_argument("torchNormal needs at least 16 values");
  std::mt19937 engine(seed);
  std::vector<float> values(count);
  const auto uniform = [&] { return float(engine() & ((1U << 24) - 1)) * 0x1p-24F; };
  // Box-Muller over blocks of 16: eight radii, then eight angles.
  const auto transform = [](float *block, size_t blocks) {
    alignas(64) float radius[8], angle[8], sines[8], cosines[8]; // see logMel
    const int n = 8;
    for (; blocks; --blocks, block += 16) {
      for (int i = 0; i < 8; ++i) {
        radius[i] = 1.0F - block[i];
        angle[i] = 2.0F * float(M_PI) * block[8 + i];
      }
      vvlogf(radius, radius, &n);
      vvsincosf(sines, cosines, angle, &n);
      for (int i = 0; i < 8; ++i) {
        const float r = std::sqrt(-2.0F * radius[i]);
        block[i] = r * cosines[i];
        block[8 + i] = r * sines[i];
      }
    }
  };
  for (float &value : values) value = uniform();
  transform(values.data(), count / 16);
  if (count % 16) { // the last 16 values are drawn again
    float *tail = values.data() + count - 16;
    for (int i = 0; i < 16; ++i) tail[i] = uniform();
    transform(tail, 1);
  }
  return values;
}

std::vector<float> logMel(std::span<const float> samples) {
  if (samples.size() < kHop || samples.size() > kMaxChunkSamples)
    throw std::invalid_argument("a chunk must have 160 to 560000 samples");
  const Tables &table = tables();
  // Dither, then pre-emphasis, with a zero-padded half window on both sides.
  const size_t count = samples.size(), pad = kFft / 2;
  std::vector<float> dithered = torchNormal(count, uint32_t(count));
  for (size_t i = 0; i < count; ++i) dithered[i] = samples[i] + 1e-5F * dithered[i];
  std::vector<float> signal(count + 2 * pad, 0.0F);
  signal[pad] = dithered[0];
  for (size_t i = 1; i < count; ++i) signal[pad + i] = dithered[i] - 0.97F * dithered[i - 1];

  const size_t frames = count / kHop;
  std::vector<float> mel(frames * kMelBins);
  constexpr size_t kStride = 128; // frames a task transforms
  float *out = mel.data();
  const float *in = signal.data();
  dispatch_apply((frames + kStride - 1) / kStride, DISPATCH_APPLY_AUTO, ^(size_t task) {
    // Aligned, because Accelerate rounds differently at different alignments,
    // and a near tie between two tokens can turn on the last bit.
    alignas(64) float windowed[kFft], real[kFft / 2], imaginary[kFft / 2];
    alignas(64) float power[kBins], row[kMelBins];
    DSPSplitComplex split{real, imaginary};
    for (size_t t = task * kStride; t < std::min(frames, (task + 1) * kStride); ++t) {
      constexpr uint32_t left = (kFft - kWindow) / 2;
      std::fill(windowed, windowed + kFft, 0.0F);
      vDSP_vmul(in + t * kHop + left, 1, table.window.data(), 1, windowed + left, 1, kWindow);
      vDSP_ctoz(reinterpret_cast<const DSPComplex *>(windowed), 2, &split, 1, kFft / 2);
      vDSP_fft_zrip(table.fft, &split, 1, 9, FFT_FORWARD); // twice the DFT
      power[0] = 0.25F * real[0] * real[0];
      power[kFft / 2] = 0.25F * imaginary[0] * imaginary[0];
      for (uint32_t k = 1; k < kFft / 2; ++k)
        power[k] = 0.25F * (real[k] * real[k] + imaginary[k] * imaginary[k]);
      for (uint32_t m = 0; m < kMelBins; ++m) {
        const auto &filter = table.filters[m];
        float sum = 0;
        for (size_t k = 0; k < filter.weights.size(); ++k)
          sum += filter.weights[k] * power[filter.first + k];
        row[m] = sum + 0x1p-24F;
      }
      const int bins = kMelBins;
      vvlogf(row, row, &bins);
      std::copy_n(row, kMelBins, out + t * kMelBins);
    }
  });

  // Each bin to zero mean and unit (sample) deviation.
  std::array<double, kMelBins> mean{}, square{};
  for (size_t t = 0; t < frames; ++t)
    for (uint32_t m = 0; m < kMelBins; ++m) mean[m] += mel[t * kMelBins + m];
  for (double &value : mean) value /= double(frames);
  for (size_t t = 0; t < frames; ++t)
    for (uint32_t m = 0; m < kMelBins; ++m) {
      const double d = mel[t * kMelBins + m] - mean[m];
      square[m] += d * d;
    }
  std::array<float, kMelBins> centre{}, scale{};
  for (uint32_t m = 0; m < kMelBins; ++m) {
    centre[m] = float(mean[m]);
    scale[m] = float(1.0 / (std::sqrt(square[m] / double(std::max<size_t>(frames, 2) - 1)) + 1e-5));
  }
  for (size_t t = 0; t < frames; ++t)
    for (uint32_t m = 0; m < kMelBins; ++m)
      mel[t * kMelBins + m] = (mel[t * kMelBins + m] - centre[m]) * scale[m];
  return mel;
}

} // namespace tsplash::cohere
