#ifndef TSPLASH_H
#define TSPLASH_H
/* tsplash for other programs. All strings are UTF-8. No C++ or Objective-C
 * exception leaves these functions. */

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tsplash_model tsplash_model;

typedef struct {
  const char *text;  /* a word, or in Chinese and Japanese a token */
  double start, end; /* seconds from the start of the audio */
} tsplash_word;

typedef struct {
  const char *text;
  const tsplash_word *words; /* punctuation of its own is left out */
  size_t word_count;
  bool truncated;        /* the model reached its token limit, mostly by repeating itself */
  size_t untimed_chunks; /* parts of at most 35 s whose words have no times */
} tsplash_transcript;

/* Whether this Mac has macOS 26.4 and a GPU with Metal 4. May be called on any
 * version since macOS 14. */
bool tsplash_supported(void);

/* The functions below return NULL if they fail, and then set *error to a
 * message to pass to tsplash_free_string. `error` may be NULL. */

/* Loads the model in a directory. `draft` is the directory of a draft that
 * makes it faster, or NULL. */
tsplash_model *tsplash_load(const char *directory, const char *draft, char **error);

/* Transcribes 16 kHz mono audio of any length, with the times of words.
 * `language` is a code such as "zh", or NULL to detect it. A model may be used
 * from any thread, but only from one at a time. */
tsplash_transcript *tsplash_transcribe(tsplash_model *model, const float *samples, size_t count,
                                       const char *language, char **error);

void tsplash_free_model(tsplash_model *model);
void tsplash_free_transcript(tsplash_transcript *transcript);
void tsplash_free_string(char *string);

#ifdef __cplusplus
}
#endif
#endif
