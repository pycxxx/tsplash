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
  struct Alignment {                  // the word timestamp heads; no vocabulary: none
    uint32_t ctcLayer, boundaryLayer; // the encoder blocks whose outputs they read
    uint32_t vocabulary, width, kernel;
    std::vector<uint32_t> dilations;
  } alignment;
};

// Reads config.json; throws on anything this implementation does not compute.
Config readConfig(const std::filesystem::path &file);

} // namespace tsplash::cohere
