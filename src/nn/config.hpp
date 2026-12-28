#pragma once
#include <cstdint>

namespace tsplash::nn {

struct DecoderConfig {
  uint32_t width, layers, heads, kvHeads, headDim, inner, vocabulary;
  float eps;
  double ropeTheta;
  uint32_t eos;
  uint32_t crossRows; // the encoder rows a cross-attention cache has room for

  // Whether kernels/decoder.metal computes these sizes.
  bool supported() const {
    return headDim == 128 && width == heads * headDim && heads % kvHeads == 0 && inner % 128 == 0 &&
           vocabulary % 128 == 0;
  }
};

} // namespace tsplash::nn
