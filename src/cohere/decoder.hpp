#pragma once
// The Transformer decoder on the GPU: greedy decoding of several streams at once.

#include "cohere/config.hpp"
#include "cohere/draft.hpp"
#include "cohere/matvec.hpp"
#include "core/safetensors.hpp"

#include <optional>

namespace tsplash::cohere {

// The checkpoint's generation limit, prompt included.
inline constexpr uint32_t kMaxPositions = 512;
inline constexpr uint32_t kCachePositions = TS_CACHE_POSITIONS;

struct Stream {
  uint32_t encoderRows = 0;
  std::vector<uint32_t> tokens; // generated, without the end token
  bool truncated = false;
  StreamCounts counts{};
};

class Decoder {
public:
  Decoder(Gpu &gpu, const Config &config, const Safetensors &weights, WeightFormat format);

  // Decodes speculatively from now on, with this many proposals a pass (0: a
  // good number for this engine). The tokens stay those of plain greedy
  // decoding: a row's arithmetic does not depend on the rows beside it.
  void setDraft(const DraftConfig &config, const Safetensors &weights, uint32_t proposals = 0);

  // Makes room for this many streams. Drops the cached keys and values.
  void reserve(uint32_t streams);
  Slice crossKeys(uint32_t stream) const;
  Slice crossValues(uint32_t stream) const;

  // Decodes every stream from the prompt. Returns the GPU's milliseconds.
  double greedy(std::span<const uint32_t> prompt, std::vector<Stream> &streams);

private:
  friend struct DecoderProbe; // the tests'
  struct Layer {
    Projection selfQkv, selfOut, crossQuery, crossOut, gate, down;
    id<MTLBuffer> selfNorms, crossNorm;
    uint32_t cache; // the target layer whose keys and values it reads
  };
  struct Draft {
    DraftConfig config;
    uint32_t proposals;
    std::vector<Layer> layers;
    Projection context, gate;
    id<MTLBuffer> slots, norm, previous, next;
  };
  Layer loadLayer(const Safetensors &weights, const std::string &prefix, uint32_t cache);
  void recordLayers(Recorder &recorder, const std::vector<Layer> &layers, uint32_t rows,
                    uint32_t run, id<MTLBuffer> table);
  void recordNorm(Recorder &recorder, id<MTLBuffer> weight, Slice from, id<MTLBuffer> to,
                  uint32_t rows);
  // One pass of the target over rows of tokens, and the tokens that follow the
  // last `outputs` of them. Each `run` rows are one stream's, in order.
  void recordTarget(Recorder &recorder, uint32_t rows, uint32_t run, uint32_t outputs,
                    id<MTLBuffer> table, id<MTLBuffer> tokens);
  void recordDraft(Recorder &recorder, uint32_t slots);
  void recordCommit(Recorder &recorder, uint32_t slots, uint32_t checked, uint32_t dispatches);

  Gpu &gpu_;
  Config config_;
  WeightFormat format_;
  std::vector<Layer> layers_;
  Projection head_;
  std::optional<Draft> draft_;
  id<MTLBuffer> embedding_, norm_, rope_;
  uint32_t streams_ = 0;
  id<MTLBuffer> selfKeys_, selfValues_, crossKeys_, crossValues_;
  // Work buffers: rows of a pass, then state by slot or stream.
  id<MTLBuffer> x_, qkv_, mixed_, inner_, hidden_, candidates_;
  id<MTLBuffer> table_, tokens_, hiddenRows_, outputs_, ended_, counts_, dispatches_;
  id<MTLBuffer> draftTable_, context_, draftHidden_, logits_, gates_, top_;
};

} // namespace tsplash::cohere
