#pragma once
// The FastConformer encoder on the GPU, through to the decoder's
// cross-attention keys and values.

#include "cohere/config.hpp"
#include "cohere/features.hpp"
#include "core/gpu.hpp"
#include "core/safetensors.hpp"
#include "nn/dense.hpp"

#include "params.h"

#include <span>

namespace tsplash::cohere {

inline constexpr uint32_t kMaxEncoderRows = (kMaxFrames + 7) / 8;
// Row buffers and cross-attention caches hold whole tiles of 64 rows.
inline constexpr uint32_t kEncoderCapacity = (kMaxEncoderRows + 127) / 128 * 128;

inline uint32_t encoderRows(uint32_t frames) { return (((frames + 1) / 2 + 1) / 2 + 1) / 2; }

class Encoder {
public:
  // `format` is of the layers' projections; the rest stays in BF16.
  Encoder(Gpu &gpu, const Config &config, const Safetensors &weights, nn::WeightFormat format);
  // Records one chunk's pass. The features must have been written to
  // `features` [frames][128]; keys and values go to the slices, by layer, head
  // and row. `taps` receive the fp32 rows after these layers.
  struct Tap {
    uint32_t layer;
    Slice rows;
  };
  void record(id<MTLCommandBuffer> commands, id<MTLBuffer> features, uint32_t frames, Slice keys,
              Slice values, std::span<const Tap> taps = {});

private:
  struct Layer {
    nn::Dense gate1, down1, qkv, out, glu, pointwise, gate2, down2;
    id<MTLBuffer> norm1, normAttention, normConv, norm2, headNorms;
    id<MTLBuffer> depthwise, alpha, beta;
  };
  id<MTLBuffer> copy(const Safetensors &weights, const std::string &name,
                     const std::vector<uint64_t> &shape);
  void norm(Recorder &recorder, id<MTLBuffer> weight, uint32_t rows);
  void feedForward(Recorder &recorder, const nn::Dense &gate, const nn::Dense &down,
                   id<MTLBuffer> weight, uint32_t rows);

  Gpu &gpu_;
  Config config_;
  bool lanes_;
  nn::Dense conv3_, conv6_, flatten_, bridge_;
  id<MTLBuffer> conv0_, conv0Bias_, conv2_, conv2Bias_, conv5_, conv5Bias_;
  id<MTLBuffer> finalNorm_, rope_;
  std::vector<Layer> layers_;
  std::vector<nn::Dense> crossKeyValue_;
  std::vector<id<MTLBuffer>> crossKeyNorm_;
  // Work buffers.
  id<MTLBuffer> imageA_, imageB_, x_, normed_, inner_, qkv_, mixed_, projected_, cross_;
};

} // namespace tsplash::cohere
