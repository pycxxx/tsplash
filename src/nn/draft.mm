#include "nn/draft.hpp"

#include "core/json.hpp"

#include "params.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace tsplash::nn {

DraftConfig readDraftConfig(const std::filesystem::path &file, const std::string &modelType,
                            const DecoderConfig &target) {
  @autoreleasepool {
    NSDictionary *root = readJson(file);
    const auto fail = [&](const std::string &what) {
      throw std::runtime_error("draft " + file.string() + ": " + what);
    };
    const auto number = [&](NSDictionary *from, NSString *key) -> double {
      if (![from isKindOfClass:[NSDictionary class]] || ![from[key] isKindOfClass:[NSNumber class]])
        fail(std::string(key.UTF8String) + " is missing");
      return [from[key] doubleValue];
    };
    if (![root[@"model_type"] isEqual:@(modelType.c_str())]) fail("unknown model_type");
    if (number(root, @"format_version") != 2)
      fail("its format_version is not 2, the one this tsplash reads");
    const DecoderConfig &d = target;
    if (number(root[@"target"], @"num_hidden_layers") != d.layers)
      fail("was trained for another model");
    const auto same = [&](NSString *key, double value) {
      if (std::fabs(number(root, key) - value) > 1e-6 * std::fabs(value))
        fail(std::string(key.UTF8String) + " differs from the model's");
    };
    same(@"hidden_size", d.width);
    same(@"num_attention_heads", d.heads);
    same(@"num_key_value_heads", d.kvHeads);
    same(@"head_dim", d.headDim);
    same(@"intermediate_size", d.inner);
    same(@"rms_norm_eps", d.eps);
    same(@"rope_theta", d.ropeTheta);
    same(@"vocab_size", d.vocabulary);
    same(@"eos_token_id", target.eos);
    DraftConfig config;
    const auto layers = [&](NSString *key) {
      NSArray *list = root[key];
      if (![list isKindOfClass:[NSArray class]] || list.count == 0)
        fail("no " + std::string(key.UTF8String));
      std::vector<uint32_t> result;
      for (NSNumber *layer in list) {
        if (![layer isKindOfClass:[NSNumber class]] || layer.unsignedIntValue >= d.layers)
          fail(std::string(key.UTF8String) + " is out of range");
        result.push_back(layer.unsignedIntValue);
      }
      return result;
    };
    config.targetLayers = layers(@"target_layers");
    config.contextLayers = layers(@"context_layers");
    if (number(root[@"conv"], @"taps") != 2 || number(root[@"conv"], @"group") != TS_CONV_GROUP)
      fail("conv must have 2 taps and groups of 16");
    config.proposals = uint32_t(number(root, @"num_proposals"));
    config.candidates = uint32_t(number(root[@"selector"], @"top_k"));
    config.rank = uint32_t(number(root[@"selector"], @"rank"));
    if (config.proposals < 1 || config.proposals > 31) fail("num_proposals must be 1 to 31");
    if (config.candidates < 1 || config.candidates > 16) fail("selector.top_k must be 1 to 16");
    if (d.vocabulary > 16384) fail("vocab_size must be at most 16384");
    if (config.rank == 0 || config.rank % 128) fail("selector.rank must be a multiple of 128");
    return config;
  }
}

} // namespace tsplash::nn
