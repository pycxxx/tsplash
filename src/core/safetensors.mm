#include "core/safetensors.hpp"

#import <Foundation/Foundation.h>

#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace tsplash {

uint16_t bf16FromFloat(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, 4);
  if ((bits & 0x7F800000U) == 0x7F800000U && (bits & 0x007FFFFFU))
    return uint16_t(bits >> 16) | 0x40;
  return uint16_t((bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16);
}

float floatFromBf16(uint16_t bits) {
  const uint32_t wide = uint32_t(bits) << 16;
  float value;
  std::memcpy(&value, &wide, 4);
  return value;
}

uint64_t TensorView::elements() const {
  uint64_t count = 1;
  for (uint64_t d : shape) count *= d;
  return count;
}

std::vector<float> TensorView::floats() const {
  std::vector<float> out(elements());
  if (dtype == "F32") {
    std::memcpy(out.data(), bytes.data(), out.size() * 4);
  } else if (dtype == "BF16" || dtype == "F16") {
    const bool brain = dtype == "BF16";
    for (size_t i = 0; i < out.size(); ++i) {
      uint16_t bits;
      std::memcpy(&bits, bytes.data() + i * 2, 2);
      if (brain) {
        out[i] = floatFromBf16(bits);
      } else {
        __fp16 half;
        std::memcpy(&half, &bits, 2);
        out[i] = half;
      }
    }
  } else {
    throw std::runtime_error("a tensor of dtype " + dtype + " is not a float tensor");
  }
  return out;
}

Safetensors::Safetensors(const std::filesystem::path &file) : path_(file.string()) {
  const int descriptor = open(path_.c_str(), O_RDONLY);
  if (descriptor < 0) throw std::runtime_error("cannot open " + path_);
  struct stat status{};
  if (fstat(descriptor, &status) != 0 || status.st_size < 8) {
    close(descriptor);
    throw std::runtime_error("not a safetensors file: " + path_);
  }
  size_ = size_t(status.st_size);
  mapping_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, descriptor, 0);
  close(descriptor);
  if (mapping_ == MAP_FAILED) {
    mapping_ = nullptr;
    throw std::runtime_error("cannot map " + path_);
  }
  const auto fail = [&](const std::string &why) {
    munmap(mapping_, size_);
    mapping_ = nullptr;
    throw std::runtime_error(path_ + ": " + why);
  };
  uint64_t header = 0;
  std::memcpy(&header, mapping_, 8);
  if (header > size_ - 8) fail("the header is longer than the file");
  const std::byte *data = static_cast<const std::byte *>(mapping_) + 8 + header;
  const uint64_t available = size_ - 8 - header;
  std::string problem;
  @autoreleasepool {
    NSData *json = [NSData dataWithBytesNoCopy:static_cast<char *>(mapping_) + 8
                                        length:header
                                  freeWhenDone:NO];
    NSDictionary *root = [NSJSONSerialization JSONObjectWithData:json options:0 error:nil];
    if (![root isKindOfClass:[NSDictionary class]])
      problem = "the header is not a JSON object";
    else
      for (NSString *key in root) {
        if ([key isEqualToString:@"__metadata__"]) continue;
        NSDictionary *entry = root[key];
        const std::string name = key.UTF8String;
        if (![entry isKindOfClass:[NSDictionary class]] ||
            ![entry[@"dtype"] isKindOfClass:[NSString class]] ||
            ![entry[@"shape"] isKindOfClass:[NSArray class]] ||
            ![entry[@"data_offsets"] isKindOfClass:[NSArray class]] ||
            [entry[@"data_offsets"] count] != 2) {
          problem = "malformed entry " + name;
          break;
        }
        TensorView view;
        view.dtype = [entry[@"dtype"] UTF8String];
        for (NSNumber *d in entry[@"shape"]) view.shape.push_back(d.unsignedLongLongValue);
        const uint64_t begin = [entry[@"data_offsets"][0] unsignedLongLongValue];
        const uint64_t end = [entry[@"data_offsets"][1] unsignedLongLongValue];
        const uint64_t width = view.dtype == "BF16" || view.dtype == "F16"  ? 2
                               : view.dtype == "F32" || view.dtype == "I32" ? 4
                               : view.dtype == "I64" || view.dtype == "F64" ? 8
                                                                            : 1;
        if (begin > end || end > available || end - begin != view.elements() * width) {
          problem = "wrong extent of " + name;
          break;
        }
        view.bytes = {data + begin, size_t(end - begin)};
        tensors_.emplace(name, std::move(view));
      }
  }
  if (!problem.empty()) fail(problem);
}

Safetensors::~Safetensors() {
  if (mapping_) munmap(mapping_, size_);
}

const TensorView &Safetensors::get(const std::string &name) const {
  const auto found = tensors_.find(name);
  if (found == tensors_.end()) throw std::runtime_error(path_ + " has no tensor " + name);
  return found->second;
}

const TensorView &Safetensors::get(const std::string &name,
                                   const std::vector<uint64_t> &shape) const {
  const TensorView &view = get(name);
  if (view.shape != shape) {
    std::string got, want;
    for (uint64_t d : view.shape) got += " " + std::to_string(d);
    for (uint64_t d : shape) want += " " + std::to_string(d);
    throw std::runtime_error(path_ + ": " + name + " has shape" + got + ", expected" + want);
  }
  return view;
}

} // namespace tsplash
