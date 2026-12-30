#pragma once
#include <array>
#include <string_view>

namespace tsplash {
// The Metal sources, which tools/embed_kernels.py writes into a C++ file, so
// that they are also there when the library is part of another program.
extern const std::array<std::string_view, 4> kKernelSources;
} // namespace tsplash
