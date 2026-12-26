#include "asr_model.hpp"

#include "cohere/model.hpp"

#import <Foundation/Foundation.h>

#include <stdexcept>

namespace tsplash {

std::unique_ptr<AsrModel> loadAsrModel(const std::filesystem::path &directory,
                                       const LoadOptions &options) {
  std::string type;
  @autoreleasepool {
    const std::string file = (directory / "config.json").string();
    NSData *data = [NSData dataWithContentsOfFile:@(file.c_str())];
    if (!data) throw std::runtime_error("cannot read " + file);
    NSDictionary *root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    if ([root isKindOfClass:[NSDictionary class]] &&
        [root[@"model_type"] isKindOfClass:[NSString class]])
      type = [root[@"model_type"] UTF8String];
  }
  if (type == "cohere_asr_v2") return cohere::load(directory, options);
  throw std::runtime_error("unsupported model type \"" + type + "\"");
}

} // namespace tsplash
