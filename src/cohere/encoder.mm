#include "cohere/encoder.hpp"

#include "splash/DenseAttention.h"

#include <cmath>
#include <cstring>

namespace tsplash::cohere {
namespace {

MTLSize threads(NSUInteger width) { return MTLSizeMake(width, 1, 1); }
uint32_t tiles(uint32_t count, uint32_t tile) { return (count + tile - 1) / tile; }

} // namespace

id<MTLBuffer> Encoder::copy(const Safetensors &weights, const std::string &name,
                            const std::vector<uint64_t> &shape) {
  const TensorView &view = weights.get(name, shape);
  if (view.dtype != "BF16") throw std::runtime_error(name + " is not BF16");
  return gpu_.buffer(view.bytes.data(), view.bytes.size());
}

// Projections of the same inputs, their outputs one after the other.
Encoder::Dense Encoder::dense(const Safetensors &weights, std::initializer_list<std::string> names,
                              uint32_t inputs, uint32_t outputsEach, bool bias) {
  Dense result;
  result.inputs = inputs;
  result.outputs = outputsEach * uint32_t(names.size());
  const uint64_t bytes = uint64_t(inputs) * outputsEach * 2;
  result.weight = gpu_.buffer(bytes * names.size());
  if (bias) result.bias = gpu_.buffer(uint64_t(result.outputs) * 2);
  size_t i = 0;
  for (const std::string &name : names) {
    const TensorView &view = weights.get(name + ".weight");
    if (view.dtype != "BF16" || view.bytes.size() != bytes || view.shape[0] != outputsEach)
      throw std::runtime_error(name + ".weight does not match config.json");
    std::memcpy(static_cast<char *>(result.weight.contents) + i * bytes, view.bytes.data(), bytes);
    if (bias) {
      const TensorView &b = weights.get(name + ".bias", {outputsEach});
      std::memcpy(static_cast<char *>(result.bias.contents) + i * outputsEach * 2, b.bytes.data(),
                  outputsEach * 2);
    }
    ++i;
  }
  return result;
}

Encoder::Encoder(Gpu &gpu, const Config &config, const Safetensors &weights)
    : gpu_(gpu), config_(config),
      // Where matmul2d leaves its results is known from Apple10 on.
      lanes_(gpu.accelerators()) {
  const auto &e = config.encoder;
  const auto &d = config.decoder;
  constexpr uint32_t C = 256;
  const std::string pre = "encoder.pre_encode.";
  conv0_ = copy(weights, pre + "conv.0.weight", {C, 1, 3, 3});
  conv0Bias_ = copy(weights, pre + "conv.0.bias", {C});
  conv2_ = copy(weights, pre + "conv.2.weight", {C, 1, 3, 3});
  conv2Bias_ = copy(weights, pre + "conv.2.bias", {C});
  conv3_ = dense(weights, {pre + "conv.3"}, C, C, true);
  conv5_ = copy(weights, pre + "conv.5.weight", {C, 1, 3, 3});
  conv5Bias_ = copy(weights, pre + "conv.5.bias", {C});
  conv6_ = dense(weights, {pre + "conv.6"}, C, C, true);
  flatten_ = dense(weights, {pre + "out"}, C * 16, e.width, true);
  { // from [channel][bin] inputs to this encoder's [bin][channel]
    auto *w = static_cast<uint16_t *>(flatten_.weight.contents);
    std::vector<uint16_t> row(C * 16);
    for (uint32_t n = 0; n < e.width; ++n, w += C * 16) {
      std::memcpy(row.data(), w, row.size() * 2);
      for (uint32_t c = 0; c < C; ++c)
        for (uint32_t f = 0; f < 16; ++f) w[f * C + c] = row[c * 16 + f];
    }
  }
  for (uint32_t l = 0; l < e.layers; ++l) {
    const std::string p = "encoder.layers." + std::to_string(l) + ".";
    const std::string attention = p + "self_attn.", conv = p + "conv.";
    Layer layer;
    layer.gate1 = dense(weights, {p + "feed_forward1.gate_proj", p + "feed_forward1.up_proj"},
                        e.width, e.inner, true);
    layer.down1 = dense(weights, {p + "feed_forward1.down_proj"}, e.inner, e.width, true);
    layer.qkv = dense(weights,
                      {attention + "linear_q", attention + "linear_k", attention + "linear_v"},
                      e.width, e.width, false);
    layer.out = dense(weights, {attention + "linear_out"}, e.width, e.width, true);
    layer.glu = dense(weights, {conv + "pointwise_conv1"}, e.width, 2 * e.width, true);
    layer.pointwise = dense(weights, {conv + "pointwise_conv2"}, e.width, e.width, true);
    layer.gate2 = dense(weights, {p + "feed_forward2.gate_proj", p + "feed_forward2.up_proj"},
                        e.width, e.inner, true);
    layer.down2 = dense(weights, {p + "feed_forward2.down_proj"}, e.inner, e.width, true);
    layer.norm1 = copy(weights, p + "norm_feed_forward1.weight", {e.width});
    layer.normAttention = copy(weights, p + "norm_self_att.weight", {e.width});
    layer.normConv = copy(weights, p + "norm_conv.weight", {e.width});
    layer.norm2 = copy(weights, p + "norm_feed_forward2.weight", {e.width});
    layer.headNorms = gpu.buffer(uint64_t(e.headDim) * 4);
    std::memcpy(layer.headNorms.contents,
                weights.get(attention + "q_norm.weight", {e.headDim}).bytes.data(), e.headDim * 2);
    std::memcpy(static_cast<char *>(layer.headNorms.contents) + e.headDim * 2,
                weights.get(attention + "k_norm.weight", {e.headDim}).bytes.data(), e.headDim * 2);

    const TensorView &kernel =
        weights.get(conv + "depthwise_conv.weight", {e.width, 1, e.convKernel});
    layer.depthwise = gpu.buffer(kernel.bytes.size());
    const auto *from = reinterpret_cast<const uint16_t *>(kernel.bytes.data());
    auto *to = static_cast<uint16_t *>(layer.depthwise.contents);
    for (uint32_t c = 0; c < e.width; ++c)
      for (uint32_t i = 0; i < e.convKernel; ++i)
        to[i * e.width + c] = from[c * e.convKernel + i];
    // y = ((sum + bias) - mean) / sqrt(var + 1e-5) * weight + offset
    const auto bias = weights.get(conv + "depthwise_conv.bias", {e.width}).floats();
    const auto scale = weights.get(conv + "batch_norm.weight", {e.width}).floats();
    const auto offset = weights.get(conv + "batch_norm.bias", {e.width}).floats();
    const auto mean = weights.get(conv + "batch_norm.running_mean", {e.width}).floats();
    const auto variance = weights.get(conv + "batch_norm.running_var", {e.width}).floats();
    layer.alpha = gpu.buffer(uint64_t(e.width) * 4);
    layer.beta = gpu.buffer(uint64_t(e.width) * 4);
    for (uint32_t c = 0; c < e.width; ++c) {
      const double alpha = double(scale[c]) / std::sqrt(double(variance[c]) + 1e-5);
      static_cast<float *>(layer.alpha.contents)[c] = float(alpha);
      static_cast<float *>(layer.beta.contents)[c] =
          float(double(offset[c]) + (double(bias[c]) - double(mean[c])) * alpha);
    }
    layers_.push_back(layer);
  }
  finalNorm_ = copy(weights, "encoder.final_norm.weight", {e.width});
  bridge_ = dense(weights, {"transf_decoder._decoder.encoder_bridge"}, e.width, d.width, false);
  for (uint32_t l = 0; l < d.layers; ++l) {
    const std::string p =
        "transf_decoder._decoder.layers." + std::to_string(l) + ".cross_attention.";
    crossKeyValue_.push_back(dense(weights, {p + "k_proj", p + "v_proj"}, d.width, d.width, false));
    crossKeyNorm_.push_back(copy(weights, p + "k_norm.weight", {d.headDim}));
  }

  rope_ = gpu.buffer(uint64_t(kMaxEncoderRows) * e.headDim / 2 * 8);
  auto *angles = static_cast<float *>(rope_.contents);
  for (uint32_t t = 0; t < kMaxEncoderRows; ++t)
    for (uint32_t i = 0; i < e.headDim / 2; ++i) {
      const float frequency = float(1.0 / std::pow(e.ropeTheta, double(2 * i) / e.headDim));
      *angles++ = std::cos(float(t) * frequency);
      *angles++ = std::sin(float(t) * frequency);
    }

  const uint64_t image = uint64_t((kMaxFrames + 1) / 2) * 64 * C * 2;
  imageA_ = gpu.buffer(image);
  imageB_ = gpu.buffer(image);
  const uint64_t rows = kEncoderCapacity;
  x_ = gpu.buffer(rows * e.width * 4);
  normed_ = gpu.buffer(rows * e.width * 2);
  inner_ = gpu.buffer(rows * e.inner * 2);
  qkv_ = gpu.buffer(rows * e.width * 3 * 2);
  mixed_ = gpu.buffer(rows * e.width * 2);
  projected_ = gpu.buffer(rows * d.width * 2);
  cross_ = gpu.buffer(rows * d.width * 2 * 2);
}

void Encoder::linear(Recorder &recorder, const char *kernel, const Dense &dense, Slice input,
                     Slice output, uint32_t rows, float scale) {
  const bool gated = std::strcmp(kernel, "dense_swiglu") == 0 || std::strcmp(kernel, "dense_glu") == 0;
  const uint32_t outputs = gated ? dense.outputs / 2 : dense.outputs;
  recorder.dispatch(gpu_.pipeline(kernel, {{0, dense.bias != nil}}),
                    {input, dense.weight, dense.bias, output},
                    LinearParams{rows, dense.inputs, outputs, scale}, 4,
                    {MTLSizeMake(outputs / TS_TILE_COLUMNS, tiles(rows, TS_TILE_ROWS), 1),
                     threads(128)});
}

void Encoder::norm(Recorder &recorder, id<MTLBuffer> weight, uint32_t rows) {
  recorder.dispatch(gpu_.pipeline("rms_norm"), {x_, weight, normed_},
                    NormParams{rows, config_.encoder.width, config_.encoder.eps}, 3,
                    {MTLSizeMake(rows, 1, 1), threads(32)});
}

void Encoder::feedForward(Recorder &recorder, const Dense &gate, const Dense &down,
                          id<MTLBuffer> weight, uint32_t rows) {
  norm(recorder, weight, rows);
  linear(recorder, "dense_swiglu", gate, normed_, inner_, rows);
  linear(recorder, "dense_residual", down, inner_, x_, rows, 0.5F);
}

void Encoder::record(id<MTLCommandBuffer> commands, id<MTLBuffer> features, uint32_t frames,
                     Slice keys, Slice values) {
  const auto &e = config_.encoder;
  const auto &d = config_.decoder;
  constexpr uint32_t C = 256;
  const uint32_t h0 = (frames + 1) / 2, h1 = (h0 + 1) / 2, rows = (h1 + 1) / 2;
  Recorder r(commands);

  const auto convolve = [&](const char *kernel, id<MTLBuffer> weight, id<MTLBuffer> bias,
                            id<MTLBuffer> from, id<MTLBuffer> to, ConvParams p) {
    r.dispatch(gpu_.pipeline(kernel), {from, weight, bias, to}, p, 4,
               {MTLSizeMake(C / 32, p.out_columns, p.out_rows), threads(32)});
  };
  convolve("conv_first", conv0_, conv0Bias_, features, imageA_, {frames, 128, h0, 64, C});
  convolve("conv_depthwise2d", conv2_, conv2Bias_, imageA_, imageB_, {h0, 64, h1, 32, C});
  linear(r, "dense_silu", conv3_, imageB_, imageA_, h1 * 32);
  convolve("conv_depthwise2d", conv5_, conv5Bias_, imageA_, imageB_, {h1, 32, rows, 16, C});
  linear(r, "dense_silu", conv6_, imageB_, imageA_, rows * 16);
  linear(r, "dense_plain_f32", flatten_, imageA_, x_, rows);

  const uint32_t D = e.headDim, H = e.heads, E = e.width;
  for (const Layer &layer : layers_) {
    feedForward(r, layer.gate1, layer.down1, layer.norm1, rows);

    norm(r, layer.normAttention, rows);
    linear(r, "dense_plain", layer.qkv, normed_, qkv_, rows);
    r.dispatch(gpu_.pipeline("head_norm_rope"), {qkv_, layer.headNorms, rope_},
               HeadNormParams{rows, H, D, 3 * E, e.eps}, 3,
               {MTLSizeMake(2 * H, rows, 1), threads(32)});
    const DenseAttentionParams attention{rows, 1.0F / std::sqrt(float(D)), D, D, D, D,
                                         3 * E, 3 * E, 3 * E, E};
    const uint32_t tile = lanes_ ? SPLASH_DENSE_ATTENTION_LANE_ROWS : SPLASH_DENSE_ATTENTION_ROWS;
    r.dispatch(gpu_.pipeline((lanes_ ? "dense_attention_lanes_" : "dense_attention_") +
                             std::to_string(D)),
               {qkv_, {qkv_, E * 2}, {qkv_, E * 4}, mixed_}, attention, 4,
               {MTLSizeMake(tiles(rows, tile), H, 1),
                threads(lanes_ ? SPLASH_DENSE_ATTENTION_LANE_THREADS
                               : SPLASH_DENSE_ATTENTION_THREADS)});
    linear(r, "dense_residual", layer.out, mixed_, x_, rows);

    norm(r, layer.normConv, rows);
    linear(r, "dense_glu", layer.glu, normed_, mixed_, rows);
    r.dispatch(gpu_.pipeline("depthwise_silu"),
               {mixed_, layer.depthwise, layer.alpha, layer.beta, normed_},
               DepthwiseParams{rows, E, e.convKernel}, 5,
               {MTLSizeMake(E / 4 / 32, rows, 1), threads(32)});
    linear(r, "dense_residual", layer.pointwise, normed_, x_, rows);

    feedForward(r, layer.gate2, layer.down2, layer.norm2, rows);
  }

  norm(r, finalNorm_, rows);
  linear(r, "dense_plain", bridge_, normed_, projected_, rows);
  const uint64_t stride = uint64_t(d.heads) * kEncoderCapacity * d.headDim * 2;
  for (uint32_t l = 0; l < d.layers; ++l) {
    linear(r, "dense_plain", crossKeyValue_[l], projected_, cross_, rows);
    r.dispatch(gpu_.pipeline("cross_store"),
               {cross_, crossKeyNorm_[l], {keys.buffer, keys.offset + l * stride},
                {values.buffer, values.offset + l * stride}},
               CrossStoreParams{rows, d.heads, d.headDim, kEncoderCapacity, d.eps}, 4,
               {MTLSizeMake(d.heads, rows, 1), threads(32)});
  }
}

} // namespace tsplash::cohere
