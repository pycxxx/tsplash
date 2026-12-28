#include "core/audio.hpp"

#import <AudioToolbox/AudioToolbox.h>
#import <Foundation/Foundation.h>

#include <stdexcept>

namespace tsplash {

std::vector<float> readAudio(const std::filesystem::path &file) {
  @autoreleasepool {
    NSURL *url = [NSURL fileURLWithPath:@(file.c_str())];
    ExtAudioFileRef audio = nullptr;
    if (ExtAudioFileOpenURL((__bridge CFURLRef)url, &audio) != noErr)
      throw std::runtime_error("cannot open audio file " + file.string());
    AudioStreamBasicDescription source{};
    UInt32 size = sizeof(source);
    ExtAudioFileGetProperty(audio, kExtAudioFileProperty_FileDataFormat, &size, &source);
    const bool exact = source.mFormatID == kAudioFormatLinearPCM &&
                       source.mSampleRate == kSampleRate && source.mChannelsPerFrame == 1 &&
                       source.mBitsPerChannel == 16;
    // Channels are averaged here: Core Audio would keep only the first of them.
    const UInt32 channels = source.mChannelsPerFrame;
    AudioStreamBasicDescription client{};
    client.mFormatID = kAudioFormatLinearPCM;
    client.mSampleRate = kSampleRate;
    client.mChannelsPerFrame = channels;
    client.mFramesPerPacket = 1;
    client.mBitsPerChannel = exact ? 16 : 32;
    client.mFormatFlags = kAudioFormatFlagIsPacked |
                          (exact ? kAudioFormatFlagIsSignedInteger : kAudioFormatFlagIsFloat);
    client.mBytesPerFrame = client.mBytesPerPacket = client.mBitsPerChannel / 8 * channels;
    OSStatus status = ExtAudioFileSetProperty(audio, kExtAudioFileProperty_ClientDataFormat,
                                              sizeof(client), &client);
    std::vector<float> samples;
    std::vector<char> block(size_t(65536) * client.mBytesPerFrame);
    while (status == noErr) {
      AudioBufferList list{1, {{channels, UInt32(block.size()), block.data()}}};
      UInt32 frames = 65536;
      status = ExtAudioFileRead(audio, &frames, &list);
      if (status != noErr || frames == 0) break;
      if (exact) {
        const int16_t *in = reinterpret_cast<const int16_t *>(block.data());
        for (UInt32 i = 0; i < frames; ++i) samples.push_back(float(in[i]) / 32768.0F);
      } else {
        const float *in = reinterpret_cast<const float *>(block.data());
        for (UInt32 i = 0; i < frames; ++i) {
          float sum = 0;
          for (UInt32 c = 0; c < channels; ++c) sum += in[i * channels + c];
          samples.push_back(sum / float(channels));
        }
      }
    }
    ExtAudioFileDispose(audio);
    if (status != noErr) throw std::runtime_error("cannot read audio file " + file.string());
    return samples;
  }
}

} // namespace tsplash
