#pragma once
// The encoder's projections, for many rows at a time (kernels/encoder.metal: dense).

#include "cohere/matvec.hpp"
#include "core/gpu.hpp"
#include "core/safetensors.hpp"

#include <initializer_list>
#include <string>

namespace tsplash::cohere {

struct Dense {
  id<MTLBuffer> weight, bias, scales; // no bias or scales: nil
  uint32_t inputs, outputs;
};

// Projections of the same inputs, their outputs one after the other, from the
// BF16 tensors NAME.weight and, with `bias`, NAME.bias. Int8 weights have one scale
// an output, which costs the GPU nothing; finer ones cost it a fifth of its time.
Dense makeDense(Gpu &gpu, const Safetensors &weights, std::initializer_list<std::string> names,
                uint32_t inputs, uint32_t outputsEach, bool bias, WeightFormat format);

// `kernel` is dense_plain, dense_plain_f32, dense_silu, dense_residual,
// dense_swiglu or dense_glu. Row buffers hold whole tiles of TS_TILE_ROWS.
void recordDense(Recorder &recorder, Gpu &gpu, const std::string &kernel, const Dense &dense,
                 Slice input, Slice output, uint32_t rows, float scale = 1.0F);

} // namespace tsplash::cohere
