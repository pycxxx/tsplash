#pragma once
// The FastConformer encoder on the GPU, through to the decoder's
// cross-attention keys and values.

#include "cohere/config.hpp"
#include "cohere/features.hpp"
#include "core/gpu.hpp"
#include "core/safetensors.hpp"

#include "params.h"

namespace tsplash::cohere {

inline constexpr uint32_t kMaxEncoderRows = (kMaxFrames + 7) / 8;
// Row buffers and cross-attention caches hold whole tiles of 64 rows.
inline constexpr uint32_t kEncoderCapacity = (kMaxEncoderRows + 127) / 128 * 128;

inline uint32_t encoderRows(uint32_t frames) {
  return (((frames + 1) / 2 + 1) / 2 + 1) / 2;
}

class Encoder {
public:
  Encoder(Gpu &gpu, const Config &config, const Safetensors &weights);
  // Records one chunk's pass. The features must have been written to
  // `features` [frames][128]; keys and values go to the slices, by layer, head
  // and row.
  void record(id<MTLCommandBuffer> commands, id<MTLBuffer> features, uint32_t frames, Slice keys,
              Slice values);

private:
  struct Dense {
    id<MTLBuffer> weight, bias;
    uint32_t inputs, outputs;
  };
  struct Layer {
    Dense gate1, down1, qkv, out, glu, pointwise, gate2, down2;
    id<MTLBuffer> norm1, normAttention, normConv, norm2, headNorms;
    id<MTLBuffer> depthwise, alpha, beta;
  };
  Dense dense(const Safetensors &weights, std::initializer_list<std::string> names,
              uint32_t inputs, uint32_t outputsEach, bool bias);
  id<MTLBuffer> copy(const Safetensors &weights, const std::string &name,
                     const std::vector<uint64_t> &shape);
  void linear(Recorder &recorder, const char *kernel, const Dense &dense, Slice input,
              Slice output, uint32_t rows, float scale = 1.0F);
  void norm(Recorder &recorder, id<MTLBuffer> weight, uint32_t rows);
  void feedForward(Recorder &recorder, const Dense &gate, const Dense &down, id<MTLBuffer> weight,
                   uint32_t rows);

  Gpu &gpu_;
  Config config_;
  bool lanes_;
  Dense conv3_, conv6_, flatten_, bridge_;
  id<MTLBuffer> conv0_, conv0Bias_, conv2_, conv2Bias_, conv5_, conv5Bias_;
  id<MTLBuffer> finalNorm_, rope_;
  std::vector<Layer> layers_;
  std::vector<Dense> crossKeyValue_;
  std::vector<id<MTLBuffer>> crossKeyNorm_;
  // Work buffers.
  id<MTLBuffer> imageA_, imageB_, x_, normed_, inner_, qkv_, mixed_, projected_, cross_;
};

} // namespace tsplash::cohere
