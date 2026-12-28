#include "core/json.hpp"

#include <stdexcept>

namespace tsplash {

NSDictionary *readJson(const std::filesystem::path &file) {
  NSData *data = [NSData dataWithContentsOfFile:@(file.c_str())];
  if (!data) throw std::runtime_error("cannot read " + file.string());
  NSDictionary *root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
  if (![root isKindOfClass:[NSDictionary class]])
    throw std::runtime_error("not a JSON object: " + file.string());
  return root;
}

} // namespace tsplash
