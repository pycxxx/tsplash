#pragma once
// Times the words of a chunk's transcript, as Transformers'
// CohereAsrV2Processor.align_word_timestamps does for one row. The CTC head
// places the words' labels on the encoder's rows (80 ms); the word boundary
// head then moves each start and end to a spectrogram frame (10 ms).

#include "asr_model.hpp"
#include "cohere/config.hpp"
#include "cohere/tokenizer.hpp"
#include "core/safetensors.hpp"

#include <filesystem>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace tsplash::cohere {

// The labels' spans of rows on the likeliest CTC path, whose score sums
// scores[row][class] over all rows. Class `classes` - 1 is the blank. Empty if
// the rows are too few.
std::vector<std::pair<int, int>> alignLabels(std::span<const float> scores, size_t classes,
                                             std::span<const uint32_t> labels);

// Starts and ends of words near their anchors, in order, that maximise the
// frames' start and end scores less `penalty` a frame of distance. Empty if
// there are none within `window` frames that leave each word `shortest` frames.
std::vector<std::pair<int, int>> placeBoundaries(std::span<const double> starts,
                                                 std::span<const double> ends,
                                                 std::span<const std::pair<int, int>> anchors,
                                                 int window, double penalty, int shortest);

class Aligner {
public:
  Aligner(const std::filesystem::path &model, const Config &config);

  struct Labelled {
    std::string text;
    std::vector<uint32_t> labels; // none for punctuation
  };
  // Words, or for text without spaces (Chinese and Japanese) tokens.
  std::vector<Labelled> split(const std::string &text, const std::string &language) const;

  // Below, `states` and `ctc` are the encoder's rows after the blocks that
  // Config::Alignment names. Both are safe to call from several threads.

  // The boundary head's logits [frame][start, end]. Needs no transcript.
  std::vector<float> boundaryScores(std::span<const float> states,
                                    std::span<const float> mel) const;
  // Times are in seconds from the chunk's start. Returns false, and no words,
  // if the chunk is too short for the text.
  bool align(const std::string &text, const std::string &language, std::span<const float> ctc,
             std::span<const float> boundary, std::vector<Word> &words) const;

private:
  struct Convolution { // over time: weights[tap][input][output]
    uint32_t inputs, outputs, taps;
    std::vector<float> weights, bias;
  };
  Convolution convolution(const std::string &name, uint32_t inputs, uint32_t outputs, uint32_t taps,
                          bool linear = false) const;

  // The CTC head's logits [row][class] of these labels, without the softmax:
  // it would take the same from every path, as each has one class in every row.
  std::vector<float> labelScores(std::span<const float> states,
                                 std::span<const uint32_t> classes) const;

  Config config_;
  Safetensors weights_; // stays mapped: the CTC head is read a class at a time
  Bpe text_, labels_;
  uint32_t blank_;
  Convolution encoderProjection_, melProjection_, classifier_;
  std::vector<float> subframes_;
  struct Block {
    std::vector<float> scale, offset;
    Convolution spread, mix;
    uint32_t dilation;
  };
  std::vector<Block> blocks_;
};

} // namespace tsplash::cohere
