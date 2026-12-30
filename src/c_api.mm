#include "tsplash.h"

#include "asr_model.hpp"

#import <Foundation/Foundation.h>

#include <array>
#include <cstring>
#include <exception>

struct tsplash_model {
  std::unique_ptr<tsplash::AsrModel> model;
};

namespace {

// What a transcript that was handed out points into.
struct Owned : tsplash_transcript {
  tsplash::Transcript source;
  std::vector<tsplash_word> list;
};

// Callers need not have an autorelease pool.
template <typename Result, typename Body> Result *guarded(char **error, const Body &body) {
  if (error) *error = nullptr;
  std::string message;
  @autoreleasepool {
    try {
      return body();
    } catch (const std::exception &caught) {
      message = caught.what();
    } catch (NSException *caught) {
      message = caught.reason.UTF8String ?: "an Objective-C exception";
    } catch (...) {
      message = "an unknown error";
    }
  }
  if (error) *error = strdup(message.c_str());
  return nullptr;
}

} // namespace

bool tsplash_supported(void) { return tsplash::supported(); }

tsplash_model *tsplash_load(const char *directory, const char *draft, char **error) {
  return guarded<tsplash_model>(error, [&] {
    tsplash::LoadOptions options;
    if (draft) options.draft = draft;
    return new tsplash_model{tsplash::loadAsrModel(directory, options)};
  });
}

tsplash_transcript *tsplash_transcribe(tsplash_model *model, const float *samples, size_t count,
                                       const char *language, char **error) {
  return guarded<tsplash_transcript>(error, [&] {
    tsplash::TranscribeOptions options;
    options.timestamps = true;
    if (language) options.language = language;
    const std::array recordings = {std::span<const float>(samples, count)};
    auto owned = std::make_unique<Owned>();
    owned->source = std::move(model->model->transcribe(recordings, options).at(0));
    const tsplash::Transcript &source = owned->source;
    for (const tsplash::Word &word : source.words)
      owned->list.push_back({word.text.c_str(), word.start, word.end});
    owned->text = source.text.c_str();
    owned->words = owned->list.data();
    owned->word_count = owned->list.size();
    owned->truncated = source.truncated;
    owned->untimed_chunks = source.untimedChunks;
    return owned.release();
  });
}

void tsplash_free_model(tsplash_model *model) {
  @autoreleasepool {
    delete model;
  }
}

void tsplash_free_transcript(tsplash_transcript *transcript) {
  delete static_cast<Owned *>(transcript);
}

void tsplash_free_string(char *string) { free(string); }
