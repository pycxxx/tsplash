#include "core/gpu.hpp"

#include "core/kernels.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mach/mach.h>
#include <stdexcept>

namespace tsplash {

bool gpuSupported() {
  if (@available(macOS 26.4, *)) {
    @autoreleasepool {
      return [MTLCreateSystemDefaultDevice() supportsFamily:MTLGPUFamilyMetal4];
    }
  }
  return false;
}

Gpu::Gpu() {
  if (@available(macOS 26.4, *))
    open();
  else
    throw std::runtime_error("tsplash needs macOS 26.4 or later");
}

void Gpu::open() {
  device_ = MTLCreateSystemDefaultDevice();
  if (!device_) throw std::runtime_error("no Metal device");
  if (![device_ supportsFamily:MTLGPUFamilyMetal4])
    throw std::runtime_error("tsplash needs a GPU of the Metal 4 family");
  accelerators_ =
      [device_ supportsFamily:MTLGPUFamilyApple10] && !std::getenv("TSPLASH_NO_ACCELERATORS");
  queue_ = [device_ newCommandQueueWithMaxCommandBufferCount:256];
  // Compiled once and then cached by macOS.
  MTLCompileOptions *options = [MTLCompileOptions new];
  options.languageVersion = MTLLanguageVersion4_0;
  for (const std::string_view kernels : kKernelSources) {
    NSString *source = [[NSString alloc] initWithBytes:kernels.data()
                                                length:kernels.size()
                                              encoding:NSUTF8StringEncoding];
    NSError *error = nil;
    id<MTLLibrary> library = [device_ newLibraryWithSource:source options:options error:&error];
    if (!library)
      throw std::runtime_error(std::string("Metal kernels: ") +
                               error.localizedDescription.UTF8String);
    libraries_.push_back(library);
  }
}

id<MTLBuffer> Gpu::buffer(uint64_t bytes) {
  id<MTLBuffer> buffer = [device_ newBufferWithLength:std::max<uint64_t>(bytes, 16)
                                              options:MTLResourceStorageModeShared];
  if (!buffer)
    throw std::runtime_error("cannot allocate " + std::to_string(bytes) + " bytes of GPU memory");
  return buffer;
}

uint64_t Gpu::available() const {
  if (const char *set = std::getenv("TSPLASH_FREE_MEMORY")) return std::strtoull(set, nullptr, 10);
  const uint64_t most = device_.recommendedMaxWorkingSetSize, used = device_.currentAllocatedSize;
  const uint64_t left = most > used ? most - used : 0;
  vm_statistics64_data_t pages;
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  const mach_port_t host = mach_host_self();
  const kern_return_t result =
      host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&pages), &count);
  mach_port_deallocate(mach_task_self(), host);
  if (result != KERN_SUCCESS) return left;
  // Besides the free pages, those of files, which can be read again, and those marked as droppable.
  const uint64_t free =
      uint64_t(pages.free_count) + pages.external_page_count + pages.purgeable_count;
  return std::min(left, free * vm_kernel_page_size);
}

id<MTLBuffer> Gpu::buffer(const void *data, uint64_t bytes) {
  id<MTLBuffer> result = buffer(bytes);
  std::memcpy(result.contents, data, bytes);
  return result;
}

id<MTLComputePipelineState> Gpu::pipeline(const std::string &name,
                                          std::initializer_list<std::pair<int, int>> constants) {
  std::string key = name;
  for (const auto &[index, value] : constants)
    key += "/" + std::to_string(index) + "=" + std::to_string(value);
  __strong id<MTLComputePipelineState> &pipeline = pipelines_[key];
  if (pipeline) return pipeline;
  MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
  for (const auto &[index, value] : constants) {
    if (index == 2) {
      [values setConstantValue:&value type:MTLDataTypeInt atIndex:NSUInteger(index)];
    } else {
      const bool flag = value != 0;
      [values setConstantValue:&flag type:MTLDataTypeBool atIndex:NSUInteger(index)];
    }
  }
  NSError *error = nil;
  id<MTLFunction> function = nil;
  for (id<MTLLibrary> library : libraries_)
    if ([library.functionNames containsObject:@(name.c_str())])
      function = [library newFunctionWithName:@(name.c_str()) constantValues:values error:&error];
  if (function) {
    MTLComputePipelineDescriptor *descriptor = [MTLComputePipelineDescriptor new];
    descriptor.computeFunction = function;
    pipeline = [device_ newComputePipelineStateWithDescriptor:descriptor
                                                      options:MTLPipelineOptionNone
                                                   reflection:nil
                                                        error:&error];
  }
  if (!pipeline)
    throw std::runtime_error("Metal kernel " + key + ": " +
                             (error ? error.localizedDescription.UTF8String : "not found"));
  return pipeline;
}

id<MTLCommandBuffer> Gpu::commands() { return [queue_ commandBufferWithUnretainedReferences]; }

Recorder::Recorder(id<MTLCommandBuffer> commands)
    : encoder_([commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]) {}

Recorder::~Recorder() { [encoder_ endEncoding]; }

void Recorder::prepare(id<MTLComputePipelineState> pipeline, std::initializer_list<Slice> buffers,
                       bool overlap) {
  if (!overlap) [encoder_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
  [encoder_ setComputePipelineState:pipeline];
  NSUInteger index = 0;
  for (const Slice &slice : buffers) {
    if (slice.buffer) [encoder_ setBuffer:slice.buffer offset:slice.offset atIndex:index];
    ++index;
  }
}

void Recorder::send(const Grid &grid) {
  if (!table_.buffer) {
    [encoder_ dispatchThreadgroups:grid.groups threadsPerThreadgroup:grid.threads];
    return;
  }
  const NSUInteger offset = table_.offset + entry_++ * 12;
  if (offset + 12 > table_.buffer.length) throw std::logic_error("the indirect table is full");
  const uint32_t counts[3] = {uint32_t(grid.groups.width), uint32_t(grid.groups.height),
                              uint32_t(grid.groups.depth)};
  std::memcpy(static_cast<char *>(table_.buffer.contents) + offset, counts, 12);
  [encoder_ dispatchThreadgroupsWithIndirectBuffer:table_.buffer
                              indirectBufferOffset:offset
                             threadsPerThreadgroup:grid.threads];
}

void await(id<MTLCommandBuffer> commands) {
  [commands waitUntilCompleted];
  if (commands.status == MTLCommandBufferStatusError)
    throw std::runtime_error(std::string("GPU error: ") +
                             commands.error.localizedDescription.UTF8String);
}

void finish(id<MTLCommandBuffer> commands) {
  [commands commit];
  await(commands);
}

} // namespace tsplash
