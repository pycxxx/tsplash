#pragma once
// A thin layer over Metal: the embedded library, pipelines, buffers and a
// command recorder. Objective-C++ only.

#import <Metal/Metal.h>

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace tsplash {

struct Slice { // a buffer from a byte offset on
  id<MTLBuffer> buffer = nil;
  NSUInteger offset = 0;
  Slice() = default;
  Slice(id<MTLBuffer> b, NSUInteger o = 0) : buffer(b), offset(o) {}
};

// Whether this Mac has the system and the GPU that the kernels need.
bool gpuSupported();

class Gpu {
public:
  Gpu(); // throws if it is not supported
  id<MTLDevice> device() const { return device_; }
  // Whether the GPU cores have neural accelerators (M5 on). The environment
  // variable TSPLASH_NO_ACCELERATORS turns their kernels off, to test the rest.
  bool accelerators() const { return accelerators_; }
  // Zero-filled, shared with the CPU.
  id<MTLBuffer> buffer(uint64_t bytes);
  id<MTLBuffer> buffer(const void *data, uint64_t bytes);
  // A kernel specialised by function constants {index, value}.
  id<MTLComputePipelineState> pipeline(const std::string &name,
                                       std::initializer_list<std::pair<int, int>> constants = {});
  id<MTLCommandBuffer> commands();
  // Bytes that new buffers can take without pushing the Mac into swapping: what
  // is free or can be dropped, within Metal's limit for a process. The
  // environment variable TSPLASH_FREE_MEMORY sets it, in bytes, for tests.
  uint64_t available() const;

private:
  void open() API_AVAILABLE(macos(26.4));
  id<MTLDevice> device_;
  bool accelerators_;
  id<MTLCommandQueue> queue_;
  std::vector<id<MTLLibrary>> libraries_;
  std::map<std::string, id<MTLComputePipelineState>> pipelines_;
};

// Dispatches in order, each after all of the earlier ones unless `overlap`.
class Recorder {
public:
  explicit Recorder(id<MTLCommandBuffer> commands);
  ~Recorder();
  Recorder(const Recorder &) = delete;

  struct Grid {
    MTLSize groups, threads;
  };
  template <typename Params>
  void dispatch(id<MTLComputePipelineState> pipeline, std::initializer_list<Slice> buffers,
                const Params &params, NSUInteger paramsIndex, Grid grid, bool overlap = false) {
    prepare(pipeline, buffers, overlap);
    [encoder_ setBytes:&params length:sizeof(Params) atIndex:paramsIndex];
    send(grid);
  }
  // The next dispatches also bind threadgroup memory 0 of this many bytes.
  void threadgroupMemory(NSUInteger bytes) {
    [encoder_ setThreadgroupMemoryLength:(bytes + 15) / 16 * 16 atIndex:0];
  }
  // From here on, group counts are written to this table and read from it by
  // the GPU, which lets a kernel cancel the dispatches still ahead.
  void indirect(Slice table) {
    table_ = table;
    entry_ = 0;
  }
  uint32_t entries() const { return entry_; }

private:
  void prepare(id<MTLComputePipelineState> pipeline, std::initializer_list<Slice> buffers,
               bool overlap);
  void send(const Grid &grid);
  id<MTLComputeCommandEncoder> encoder_;
  Slice table_;
  uint32_t entry_ = 0;
};

// Commits and waits; throws if the GPU reported an error.
void finish(id<MTLCommandBuffer> commands);
void await(id<MTLCommandBuffer> commands);
inline double gpuMilliseconds(id<MTLCommandBuffer> first, id<MTLCommandBuffer> last) {
  return (last.GPUEndTime - first.GPUStartTime) * 1e3;
}

} // namespace tsplash
