#pragma once
#include <cstdint>
#include <filesystem>
#include <vector>

namespace tsplash::cohere {

struct Config {
  struct Encoder {
    uint32_t width, layers, heads, inner, convKernel, headDim;
    float eps;
    double ropeTheta;
  } encoder;
  struct Decoder {
    uint32_t width, layers, heads, kvHeads, headDim, inner, vocabulary;
    float eps;
    double ropeTheta;
  } decoder;
  uint32_t eos;
};

// Reads config.json; throws on anything this implementation does not compute.
Config readConfig(const std::filesystem::path &file);

} // namespace tsplash::cohere
