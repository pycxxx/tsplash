#pragma once
// Objective-C++ only.

#import <Foundation/Foundation.h>

#include <filesystem>

namespace tsplash {

// The object in a JSON file. Throws if there is none.
NSDictionary *readJson(const std::filesystem::path &file);

} // namespace tsplash
