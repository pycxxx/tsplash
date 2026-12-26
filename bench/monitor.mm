// Loaded into an engine with DYLD_INSERT_LIBRARIES by bench/resources.py, so that
// every engine is measured the same way. At exit, writes to $MONITOR_OUT:
//   footprint_bytes  peak memory footprint of the process, as Activity Monitor counts it
//   metal_bytes      peak of its Metal buffers. Weights used straight from a mapped file
//                    count here but not in the footprint, so compare both
//   gpu_joules, gpu_peak_watts, gpu_peak_percent   of the whole GPU, so of a quiet Mac;
//                    peaks are averages over 500 ms or a
//                    little more, as the energy counter can be 100 ms late
// GPU energy comes from IOReport, the private library behind powermetrics, which
// needs no root this way.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <atomic>
#include <chrono>
#include <deque>
#include <dlfcn.h>
#include <libproc.h>
#include <pthread.h>
#include <sys/resource.h>
#include <unistd.h>

namespace {

using Clock = std::chrono::steady_clock;

template <typename F> F symbol(const char *name) {
  static void *library = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW);
  void *found = library ? dlsym(library, name) : nullptr;
  if (!found) {
    std::fprintf(stderr, "monitor: no %s\n", name);
    _exit(3);
  }
  return reinterpret_cast<F>(found);
}

struct Energy {
  CFMutableDictionaryRef channels = nullptr;
  CFTypeRef subscription = nullptr;
  CFDictionaryRef last = nullptr;
  Clock::time_point begun, at;
  double joules = 0, active = 0, residencies = 0; // so far
  double watts = 0, percent = 0;                  // peaks
  struct Point {
    double seconds, joules, active, residencies;
  };
  std::deque<Point> points; // where the energy counter moved, the last 500 ms and one before

  CFDictionaryRef sample() {
    static auto create = symbol<CFDictionaryRef (*)(CFTypeRef, CFMutableDictionaryRef, CFTypeRef)>(
        "IOReportCreateSamples");
    return create(subscription, channels, nullptr);
  }
  void start() {
    auto copy = symbol<CFMutableDictionaryRef (*)(CFStringRef, CFStringRef, uint64_t, uint64_t,
                                                  uint64_t)>("IOReportCopyChannelsInGroup");
    auto merge = symbol<void (*)(CFMutableDictionaryRef, CFDictionaryRef, CFTypeRef)>(
        "IOReportMergeChannels");
    auto subscribe = symbol<CFTypeRef (*)(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *,
                                          uint64_t, CFTypeRef)>("IOReportCreateSubscription");
    CFMutableDictionaryRef wanted = copy(CFSTR("Energy Model"), nullptr, 0, 0, 0);
    merge(wanted, copy(CFSTR("GPU Stats"), CFSTR("GPU Performance States"), 0, 0, 0), nullptr);
    subscription = subscribe(nullptr, wanted, &channels, 0, nullptr);
    last = sample();
    at = begun = Clock::now();
  }
  void step() {
    static auto delta = symbol<CFDictionaryRef (*)(CFDictionaryRef, CFDictionaryRef, CFTypeRef)>(
        "IOReportCreateSamplesDelta");
    static auto name = symbol<CFStringRef (*)(CFDictionaryRef)>("IOReportChannelGetChannelName");
    static auto unit = symbol<CFStringRef (*)(CFDictionaryRef)>("IOReportChannelGetUnitLabel");
    static auto integer =
        symbol<int64_t (*)(CFDictionaryRef, int)>("IOReportSimpleGetIntegerValue");
    static auto states = symbol<int (*)(CFDictionaryRef)>("IOReportStateGetCount");
    static auto state = symbol<CFStringRef (*)(CFDictionaryRef, int)>("IOReportStateGetNameForIndex");
    static auto residency = symbol<int64_t (*)(CFDictionaryRef, int)>("IOReportStateGetResidency");
    @autoreleasepool {
      CFDictionaryRef now = sample();
      const auto time = Clock::now();
      const double before = joules;
      NSDictionary *change = CFBridgingRelease(delta(last, now, nullptr));
      CFRelease(last);
      last = now;
      at = time;
      for (id item in change[@"IOReportChannels"]) {
        CFDictionaryRef channel = (__bridge CFDictionaryRef)item;
        NSString *label = (__bridge NSString *)name(channel);
        if ([label isEqual:@"GPU Energy"]) {
          NSString *u = [(__bridge NSString *)unit(channel)
              stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
          const double scale = [u isEqual:@"nJ"] ? 1e-9 : [u isEqual:@"uJ"] ? 1e-6 : 1e-3;
          joules += double(integer(channel, 0)) * scale;
        } else if ([label isEqual:@"GPUPH"]) {
          for (int i = 0; i < states(channel); ++i) {
            const double r = double(residency(channel, i));
            residencies += r;
            NSString *s = (__bridge NSString *)state(channel, i);
            if (![s isEqual:@"OFF"] && ![s isEqual:@"IDLE"] && ![s isEqual:@"DOWN"]) active += r;
          }
        }
      }
      if (joules == before) return;
      const Point point{std::chrono::duration<double>(time - begun).count(), joules, active,
                        residencies};
      while (points.size() > 1 && point.seconds - points[1].seconds >= 0.5) points.pop_front();
      if (!points.empty() && point.seconds - points[0].seconds >= 0.5) {
        const Point &first = points[0];
        watts = std::max(watts, (joules - first.joules) / (point.seconds - first.seconds));
        if (residencies > first.residencies)
          percent = std::max(percent,
                             100 * (active - first.active) / (residencies - first.residencies));
      }
      points.push_back(point);
    }
  }
};

std::atomic<bool> stop{false};
uint64_t metal = 0;
Energy *energy; // made in begin(), which runs before this file's own globals are
pthread_t thread;

void *watch(void *) {
  @autoreleasepool {
    // On Apple silicon this is the one device object every caller gets.
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    energy->start();
    while (!stop) {
      metal = std::max<uint64_t>(metal, device.currentAllocatedSize);
      if (Clock::now() - energy->at >= std::chrono::milliseconds(20)) energy->step();
      usleep(1000);
    }
    energy->step();
  }
  return nullptr;
}

void finish() {
  stop = true;
  pthread_join(thread, nullptr);
  rusage_info_v4 usage{};
  proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t *>(&usage));
  if (FILE *out = std::fopen(getenv("MONITOR_OUT"), "w")) {
    std::fprintf(out,
                 "{\"footprint_bytes\": %llu, \"metal_bytes\": %llu, \"gpu_joules\": %.4f, "
                 "\"gpu_peak_watts\": %.3f, \"gpu_peak_percent\": %.1f}\n",
                 usage.ri_lifetime_max_phys_footprint, metal, energy->joules, energy->watts,
                 energy->percent);
    std::fclose(out);
  }
}

__attribute__((constructor)) void begin() {
  if (!getenv("MONITOR_OUT")) return;
  unsetenv("DYLD_INSERT_LIBRARIES");
  energy = new Energy;
  pthread_create(&thread, nullptr, watch, nullptr);
  atexit(finish);
}

} // namespace
