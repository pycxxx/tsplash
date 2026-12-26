#pragma once
// Read-only, memory-mapped safetensors files.

#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace tsplash {

struct TensorView {
  std::string dtype;
  std::vector<uint64_t> shape;
  std::span<const std::byte> bytes;
  uint64_t elements() const;
  // The values as fp32, from BF16, F16 or F32.
  std::vector<float> floats() const;
};

class Safetensors {
public:
  explicit Safetensors(const std::filesystem::path &file);
  ~Safetensors();
  Safetensors(const Safetensors &) = delete;
  Safetensors &operator=(const Safetensors &) = delete;

  bool contains(const std::string &name) const { return tensors_.count(name) != 0; }
  // Throws unless the tensor is there with this shape.
  const TensorView &get(const std::string &name, const std::vector<uint64_t> &shape) const;
  const TensorView &get(const std::string &name) const;
  const std::map<std::string, TensorView> &tensors() const { return tensors_; }

private:
  std::string path_;
  void *mapping_ = nullptr;
  size_t size_ = 0;
  std::map<std::string, TensorView> tensors_;
};

uint16_t bf16FromFloat(float value); // rounds to nearest, ties to even
float floatFromBf16(uint16_t bits);

} // namespace tsplash
