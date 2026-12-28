#include "cohere/config.hpp"

#import <Foundation/Foundation.h>

#include <stdexcept>
#include <string>

namespace tsplash::cohere {
namespace {

double number(NSDictionary *from, NSString *key) {
  id value = from[key];
  if (![value isKindOfClass:[NSNumber class]])
    throw std::runtime_error(std::string("config.json: ") + key.UTF8String + " is missing");
  return [value doubleValue];
}

void require(NSDictionary *from, NSString *key, id expected) {
  id value = from[key];
  if (value && ![value isEqual:expected])
    throw std::runtime_error(std::string("config.json: unsupported ") + key.UTF8String + " " +
                             [value description].UTF8String);
}

double ropeTheta(NSDictionary *from) {
  NSDictionary *rope = from[@"rope_parameters"];
  if (![rope isKindOfClass:[NSDictionary class]])
    throw std::runtime_error("config.json: rope_parameters is missing");
  require(rope, @"rope_type", @"default");
  return number(rope, @"rope_theta");
}

} // namespace

Config readConfig(const std::filesystem::path &file) {
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:@(file.c_str())];
    if (!data) throw std::runtime_error("cannot read " + file.string());
    NSDictionary *root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    NSDictionary *enc = root[@"encoder_config"], *dec = root[@"decoder_config"];
    if (![enc isKindOfClass:[NSDictionary class]] || ![dec isKindOfClass:[NSDictionary class]])
      throw std::runtime_error(file.string() + " has no encoder_config and decoder_config");
    Config c{};
    require(root, @"model_type", @"cohere_asr_v2");
    require(root, @"tie_word_embeddings", @YES);
    if (root[@"quantization"] || root[@"quantization_config"])
      throw std::runtime_error("only the official BF16 checkpoints are supported");
    c.eos = uint32_t(number(root, @"eos_token_id"));

    c.encoder.width = uint32_t(number(enc, @"hidden_size"));
    c.encoder.layers = uint32_t(number(enc, @"num_hidden_layers"));
    c.encoder.heads = uint32_t(number(enc, @"num_attention_heads"));
    c.encoder.inner = uint32_t(number(enc, @"intermediate_size"));
    c.encoder.convKernel = uint32_t(number(enc, @"conv_kernel_size"));
    c.encoder.headDim = c.encoder.width / c.encoder.heads;
    c.encoder.eps = float(number(enc, @"rms_norm_eps"));
    c.encoder.ropeTheta = ropeTheta(enc);
    require(enc, @"hidden_act", @"silu");
    require(enc, @"subsampling_act", @"silu");
    require(enc, @"attention_bias", @NO);
    require(enc, @"attention_output_bias", @YES);
    require(enc, @"mlp_bias", @YES);
    require(enc, @"convolution_bias", @YES);
    require(enc, @"qk_norm", @YES);
    require(enc, @"feed_forward_residual_scale", @0.5);
    require(enc, @"num_mel_bins", @128);
    require(enc, @"subsampling_factor", @8);
    require(enc, @"subsampling_conv_channels", @256);
    require(enc, @"subsampling_conv_kernel_size", @3);
    require(enc, @"subsampling_conv_stride", @2);
    if ((c.encoder.headDim != 96 && c.encoder.headDim != 160) || c.encoder.width % 128 ||
        c.encoder.inner % 128)
      throw std::runtime_error("config.json: unsupported encoder dimensions");

    c.decoder.width = uint32_t(number(dec, @"hidden_size"));
    c.decoder.layers = uint32_t(number(dec, @"num_hidden_layers"));
    c.decoder.heads = uint32_t(number(dec, @"num_attention_heads"));
    c.decoder.kvHeads = uint32_t(number(dec, @"num_key_value_heads"));
    c.decoder.headDim = uint32_t(number(dec, @"head_dim"));
    c.decoder.inner = uint32_t(number(dec, @"intermediate_size"));
    c.decoder.vocabulary = uint32_t(number(dec, @"vocab_size"));
    c.decoder.eps = float(number(dec, @"rms_norm_eps"));
    c.decoder.ropeTheta = ropeTheta(dec);
    require(dec, @"hidden_act", @"silu");
    require(dec, @"attention_bias", @NO);
    require(dec, @"mlp_bias", @NO);
    require(dec, @"encoder_hidden_size", enc[@"hidden_size"]);
    if (c.decoder.headDim != 128 || c.decoder.width != c.decoder.heads * 128 ||
        c.decoder.heads % c.decoder.kvHeads || c.decoder.inner % 128 ||
        c.decoder.vocabulary % 128)
      throw std::runtime_error("config.json: unsupported decoder dimensions");

    if (NSDictionary *heads = root[@"alignment_head_config"]) {
      auto &a = c.alignment;
      a.ctcLayer = uint32_t(number(heads, @"word_timestamp_layer"));
      a.boundaryLayer = uint32_t(number(heads, @"word_boundary_layer"));
      a.vocabulary = uint32_t(number(heads, @"vocab_size"));
      a.width = uint32_t(number(heads, @"hidden_size"));
      a.kernel = uint32_t(number(heads, @"kernel_size"));
      for (NSNumber *dilation in heads[@"word_boundary_dilations"])
        a.dilations.push_back(dilation.unsignedIntValue);
      require(heads, @"hidden_act", @"gelu");
      if (a.ctcLayer >= c.encoder.layers || a.boundaryLayer >= c.encoder.layers || !(a.kernel % 2))
        throw std::runtime_error("config.json: unsupported alignment heads");
    }
    return c;
  }
}

} // namespace tsplash::cohere
