#pragma once
// A Transformer decoder with cross-attention on the GPU: greedy decoding of
// several streams at once. RMS norms before each sublayer, grouped-query
// self-attention with rotary positions, normalised queries and keys, SwiGLU, and
// an output projection tied to the embedding.

#include "core/safetensors.hpp"
#include "nn/draft.hpp"
#include "nn/matvec.hpp"

#include <optional>

namespace tsplash::nn {

// A stream's tokens at most, prompt included.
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
  // The tensors are PREFIXembedding.token_embedding.weight, PREFIXfinal_norm.weight
  // and PREFIXlayers.N.{self_attention,cross_attention,ffn}.*.
  Decoder(Gpu &gpu, const DecoderConfig &config, const Safetensors &weights,
          const std::string &prefix, WeightFormat format);

  // Decodes speculatively from now on, with this many proposals a pass (0: the
  // default). Throws if the draft was trained for fewer. The tokens stay those of plain greedy
  // decoding: a row's arithmetic does not depend on the rows beside it.
  void setDraft(const DraftConfig &config, const Safetensors &weights, uint32_t proposals = 0);

  // Makes room for this many streams. Drops the cached keys and values.
  void reserve(uint32_t streams);
  uint32_t reserved() const { return streams_; }
  uint64_t streamBytes(); // that a stream takes
  Slice crossKeys(uint32_t stream) const;
  Slice crossValues(uint32_t stream) const;

  // Decodes every stream from the prompt. Returns the GPU's milliseconds.
  double greedy(std::span<const uint32_t> prompt, std::vector<Stream> &streams);

private:
  friend struct DecoderProbe; // the tests'
  struct Layer {
    Projection selfQkv, selfOut, crossQuery, crossOut, gate, down;
    id<MTLBuffer> selfNorms, crossNorm;
    uint32_t cache; // the layer of the self-attention cache that it keeps
  };
  // DFlash 2's convolution around a sublayer.
  struct Conv {
    id<MTLBuffer> norm, base;
    Projection dynamic;
  };
  struct DraftLayer {
    Layer layer;
    uint32_t cross;     // the target layer whose cross-attention cache it reads
    Projection context; // the keys and values of the tokens so far
    Conv self, crossed, ffn;
  };
  struct Draft {
    DraftConfig config;
    uint32_t proposals;
    std::vector<DraftLayer> layers;
    std::vector<Projection> fuse; // one for each context layer's outputs
    Projection gate;
    id<MTLBuffer> mask, norm, previous, next;
  };
  // Without `norms`, the projections take rows that are normalised already.
  Layer loadLayer(const Safetensors &weights, const std::string &prefix, uint32_t cache,
                  bool norms);
  uint32_t cacheLayers() const;
  struct StreamBuffer {
    id<MTLBuffer> __strong *buffer;
    uint64_t bytes; // a stream
  };
  std::vector<StreamBuffer> streamBuffers();
  void recordSelfAttention(Recorder &recorder, const Layer &layer, id<MTLBuffer> input,
                           uint32_t rows, uint32_t run, id<MTLBuffer> table, bool wholeRun,
                           bool overlap = false);
  void recordCrossAttention(Recorder &recorder, const Layer &layer, uint32_t cache,
                            id<MTLBuffer> input, uint32_t rows, uint32_t run, id<MTLBuffer> table);
  void recordNorm(Recorder &recorder, id<MTLBuffer> weight, Slice from, id<MTLBuffer> to,
                  uint32_t rows);
  // One pass of the target over rows of tokens, and the tokens that follow the
  // last `outputs` of them. Each `run` rows are one stream's, in order.
  void recordTarget(Recorder &recorder, uint32_t rows, uint32_t run, uint32_t outputs,
                    id<MTLBuffer> table, id<MTLBuffer> tokens);
  // Adds the rows a pass of the target has just run to the draft's context.
  void recordContext(Recorder &recorder, uint32_t rows, id<MTLBuffer> table);
  void recordDraft(Recorder &recorder, uint32_t slots);
  void recordCommit(Recorder &recorder, uint32_t slots, uint32_t checked, uint32_t dispatches);

  Gpu &gpu_;
  DecoderConfig config_;
  WeightFormat format_;
  std::vector<Layer> layers_;
  Projection head_;
  std::optional<Draft> draft_;
  id<MTLBuffer> embedding_, norm_, rope_;
  uint32_t streams_ = 0;
  id<MTLBuffer> selfKeys_, selfValues_, crossKeys_, crossValues_;
  // Work buffers: rows of a pass, then state by slot or stream.
  id<MTLBuffer> x_, qkv_, mixed_, inner_, hidden_, candidates_;
  id<MTLBuffer> table_, tokens_, outputs_, ended_, counts_, dispatches_;
  id<MTLBuffer> fused_, convolved_, dynamic_, draftHidden_, logits_, gates_, top_;
};

} // namespace tsplash::nn
