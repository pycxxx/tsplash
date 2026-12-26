#pragma once
// Projections for a few rows at a time (kernels/decoder.metal: matvec).

#include "core/gpu.hpp"

#include "params.h"

#include <span>
#include <vector>

namespace tsplash::cohere {

enum class WeightFormat { Bf16, Int8 };
enum class Matvec { Store = 0, Residual = 1, Swiglu = 2, Argmax = 3 };

struct Projection {
  id<MTLBuffer> codes, scales;
  WeightFormat format;
  bool accelerated; // laid out for the neural accelerators' tile
  uint32_t inputs = 0, outputs = 0;
  // Input rows are RMS-normalised first; the norm's weight is folded in.
  bool normalize = false;
  float eps = 0;
};

// Rows [outputs][inputs], several matrices one after the other. `inputNorm`
// multiplies the input columns.
Projection makeProjection(Gpu &gpu, std::span<const std::vector<float>> matrices, uint32_t inputs,
                          WeightFormat format, std::span<const float> inputNorm = {},
                          float eps = 0);

// Outputs that share a candidate (value, token) of Argmax.
inline uint32_t argmaxColumns(const Projection &p) { return p.accelerated ? 32 : 128; }

// Input buffers hold a multiple of 8 rows. A row's result does not depend on
// the rows beside it or on their number.
void recordMatvec(Recorder &recorder, Gpu &gpu, const Projection &projection, Matvec kind,
                  Slice input, Slice output, uint32_t rows, bool overlap = false);

} // namespace tsplash::cohere
