#include "cohere/matvec.hpp"

#include "core/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tsplash::cohere {

Projection makeProjection(Gpu &gpu, std::span<const std::vector<float>> matrices, uint32_t inputs,
                          WeightFormat format, std::span<const float> inputNorm, float eps) {
  Projection p;
  p.format = format;
  p.accelerated = gpu.accelerators();
  p.inputs = inputs;
  p.normalize = !inputNorm.empty();
  p.eps = eps;
  for (const auto &matrix : matrices) p.outputs += uint32_t(matrix.size() / inputs);
  constexpr uint32_t L = TS_LANES, G = TS_QUANT_GROUP;
  if (inputs % G || p.outputs % (L * TS_BLOCKS_PER_GROUP))
    throw std::runtime_error("unsupported projection dimensions");
  const bool int8 = format == WeightFormat::Int8;
  p.codes = gpu.buffer(uint64_t(p.outputs) * inputs * (int8 ? 1 : 2));
  p.scales = gpu.buffer(int8 ? uint64_t(p.outputs) * (inputs / G) * 2 : 16);
  auto *codes = static_cast<int8_t *>(p.codes.contents);
  auto *wide = static_cast<uint16_t *>(p.codes.contents);
  auto *scales = static_cast<__fp16 *>(p.scales.contents);
  std::vector<float> row(inputs);
  uint32_t output = 0;
  for (const auto &matrix : matrices)
    for (size_t at = 0; at < matrix.size(); at += inputs, ++output) {
      for (uint32_t k = 0; k < inputs; ++k)
        row[k] = matrix[at + k] * (p.normalize ? inputNorm[k] : 1.0F);
      const uint64_t block = output / L, lane = output % L;
      // Four consecutive inputs of an output lie together, lanes side by side.
      const auto place = [&](uint32_t k) -> uint64_t {
        if (p.accelerated) return uint64_t(output) * inputs + k;
        return (block * inputs + k / 4 * 4) * L + lane * 4 + k % 4;
      };
      if (!int8) {
        for (uint32_t k = 0; k < inputs; ++k) wide[place(k)] = bf16FromFloat(row[k]);
        continue;
      }
      for (uint32_t g = 0; g < inputs / G; ++g) {
        float largest = 0;
        for (uint32_t k = 0; k < G; ++k) largest = std::max(largest, std::fabs(row[g * G + k]));
        const float scale = float(__fp16(largest / 127.0F));
        scales[(block * (inputs / G) + g) * L + lane] = scale;
        for (uint32_t k = 0; k < G; ++k)
          codes[place(g * G + k)] =
              scale > 0
                  ? int8_t(std::clamp(std::nearbyint(row[g * G + k] / scale), -127.0F, 127.0F))
                  : int8_t(0);
      }
    }
  return p;
}

void recordMatvec(Recorder &recorder, Gpu &gpu, const Projection &projection, Matvec kind,
                  Slice input, Slice output, uint32_t rows, bool overlap) {
  if (projection.accelerated) {
    const uint32_t factors = kind == Matvec::Swiglu ? 2 : 1, outputs = projection.outputs / factors;
    recorder.threadgroupMemory(TS_SPLITS * factors * TS_SPLITS * TS_LANES * 4);
    recorder.dispatch(gpu.pipeline(projection.format == WeightFormat::Int8 ? "accelerated_int8"
                                                                           : "accelerated_bf16",
                                   {{1, projection.normalize}, {2, int(kind)}}),
                      {input, projection.codes, projection.scales, output},
                      MatvecParams{rows, projection.inputs, outputs, projection.eps}, 4,
                      {MTLSizeMake(outputs / TS_LANES, (rows + TS_SPLITS - 1) / TS_SPLITS, 1),
                       MTLSizeMake(TS_LANES * TS_SPLITS, 1, 1)},
                      overlap);
    return;
  }
  const uint32_t tile = rows > 4 ? 8 : rows > 2 ? 4 : rows;
  const uint32_t outputs = kind == Matvec::Swiglu ? projection.outputs / 2 : projection.outputs;
  const bool argmax = kind == Matvec::Argmax;
  const uint32_t factors = kind == Matvec::Swiglu ? 2 : 1;
  recorder.threadgroupMemory(argmax ? TS_BLOCKS_PER_GROUP * tile * 8
                                    : TS_SPLITS * factors * tile * TS_LANES * 4);
  const uint32_t columns = argmax ? TS_LANES * TS_BLOCKS_PER_GROUP : TS_LANES;
  recorder.dispatch(gpu.pipeline(std::string(argmax ? "matvec_argmax_" : "matvec_") +
                                     (projection.format == WeightFormat::Int8 ? "int8_" : "bf16_") +
                                     std::to_string(tile),
                                 {{1, projection.normalize}, {2, int(kind)}}),
                    {input, projection.codes, projection.scales, output},
                    MatvecParams{rows, projection.inputs, outputs, projection.eps}, 4,
                    {MTLSizeMake(outputs / columns, (rows + tile - 1) / tile, 1),
                     MTLSizeMake(TS_LANES * (argmax ? TS_BLOCKS_PER_GROUP : TS_SPLITS), 1, 1)},
                    overlap);
}

} // namespace tsplash::cohere
