#include "cohere/dense.hpp"

#include "params.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <dispatch/dispatch.h>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace tsplash::cohere {
namespace {

// One output's weights to int8. Returns the scale, chosen for the least squared error
// from the one that clips nothing down.
float quantize(const uint16_t *weights, uint32_t inputs, float *row, int8_t *codes) {
  float largest = 0;
  for (uint32_t k = 0; k < inputs; ++k) {
    row[k] = std::bit_cast<float>(uint32_t(weights[k]) << 16);
    largest = std::max(largest, std::fabs(row[k]));
  }
  if (largest == 0) {
    std::memset(codes, 0, inputs);
    return 0;
  }
  const auto code = [](float x) { return std::clamp(std::rint(x), -127.0F, 127.0F); };
  float share = 1, least = INFINITY; // of the largest weight; what is above it is clipped
  const auto attempt = [&](float candidate) {
    const float s = largest / 127.0F * candidate, inverse = 1.0F / s;
    float error[8] = {};
    for (uint32_t k = 0; k < inputs; k += 8)
      for (uint32_t i = 0; i < 8; ++i) {
        const float d = row[k + i] - s * code(row[k + i] * inverse);
        error[i] += d * d;
      }
    const float sum = std::accumulate(error, error + 8, 0.0F);
    if (sum < least) {
      least = sum;
      share = candidate;
    }
  };
  for (float candidate = 1; candidate > 0.3F; candidate -= 0.12F) attempt(candidate);
  for (float step : {0.06F, 0.03F, 0.015F}) {
    const float middle = share;
    if (middle + step <= 1) attempt(middle + step);
    attempt(middle - step);
  }
  const float scale = largest / 127.0F * share;
  const float inverse = 1.0F / scale;
  for (uint32_t k = 0; k < inputs; ++k) codes[k] = int8_t(code(row[k] * inverse));
  return scale;
}

} // namespace

Dense makeDense(Gpu &gpu, const Safetensors &weights, std::initializer_list<std::string> names,
                uint32_t inputs, uint32_t outputsEach, bool bias, WeightFormat format) {
  const bool int8 = format == WeightFormat::Int8;
  if (inputs % TS_DENSE_CHUNK || outputsEach % TS_TILE_COLUMNS)
    throw std::runtime_error("unsupported projection dimensions");
  Dense result;
  result.inputs = inputs;
  result.outputs = outputsEach * uint32_t(names.size());
  const uint64_t elements = uint64_t(inputs) * outputsEach;
  result.weight = gpu.buffer(elements * names.size() * (int8 ? 1 : 2));
  if (int8) result.scales = gpu.buffer(uint64_t(result.outputs) * 4);
  if (bias) result.bias = gpu.buffer(uint64_t(result.outputs) * 2);
  uint64_t first = 0; // output
  for (const std::string &name : names) {
    const TensorView &view = weights.get(name + ".weight");
    if (view.dtype != "BF16" || view.bytes.size() != elements * 2 || view.shape[0] != outputsEach)
      throw std::runtime_error(name + ".weight does not match config.json");
    if (int8) {
      const auto *from = reinterpret_cast<const uint16_t *>(view.bytes.data());
      auto *codes = static_cast<int8_t *>(result.weight.contents) + first * inputs;
      auto *scales = static_cast<float *>(result.scales.contents) + first;
      constexpr size_t kBlock = 64;
      dispatch_apply(outputsEach / kBlock, DISPATCH_APPLY_AUTO, ^(size_t block) {
        std::vector<float> row(inputs);
        for (size_t n = block * kBlock; n < (block + 1) * kBlock; ++n)
          scales[n] = quantize(from + n * inputs, inputs, row.data(), codes + n * inputs);
      });
    } else {
      std::memcpy(static_cast<char *>(result.weight.contents) + first * inputs * 2,
                  view.bytes.data(), view.bytes.size());
    }
    if (bias) {
      const TensorView &b = weights.get(name + ".bias", {outputsEach});
      std::memcpy(static_cast<char *>(result.bias.contents) + first * 2, b.bytes.data(),
                  outputsEach * 2);
    }
    first += outputsEach;
  }
  return result;
}

void recordDense(Recorder &recorder, Gpu &gpu, const std::string &kernel, const Dense &dense,
                 Slice input, Slice output, uint32_t rows, float scale) {
  const bool gated = kernel == "dense_swiglu" || kernel == "dense_glu";
  const uint32_t outputs = gated ? dense.outputs / 2 : dense.outputs;
  recorder.dispatch(gpu.pipeline(kernel + (dense.scales ? "_int8" : ""),
                                 {{0, dense.bias != nil}}),
                    {input, dense.weight, dense.bias, output, dense.scales},
                    LinearParams{rows, dense.inputs, outputs, scale}, 5,
                    {MTLSizeMake(outputs / TS_TILE_COLUMNS,
                                 (rows + TS_TILE_ROWS - 1) / TS_TILE_ROWS, 1),
                     MTLSizeMake(128, 1, 1)});
}

} // namespace tsplash::cohere
