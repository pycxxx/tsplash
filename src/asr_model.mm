#include "asr_model.hpp"

#include "cohere/model.hpp"
#include "core/gpu.hpp"
#include "core/json.hpp"

#include <stdexcept>

namespace tsplash {

bool supported() { return gpuSupported(); }

std::unique_ptr<AsrModel> loadAsrModel(const std::filesystem::path &directory,
                                       const LoadOptions &options) {
  std::string type;
  @autoreleasepool {
    id value = readJson(directory / "config.json")[@"model_type"];
    if ([value isKindOfClass:[NSString class]]) type = [value UTF8String];
  }
  if (type == "cohere_asr_v2") return cohere::load(directory, options);
  throw std::runtime_error("unsupported model type \"" + type + "\"");
}

} // namespace tsplash
