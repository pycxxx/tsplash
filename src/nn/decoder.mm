#include "nn/decoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <stdexcept>

namespace tsplash::nn {
namespace {

constexpr uint32_t kPromptRows = 8; // the longest prompt
constexpr uint32_t kStepsPerBuffer = 16;
constexpr uint32_t kDraftStepsPerBuffer = 4;
// With the last token, a tile of 8 rows. 15, two tiles, is only faster for one
// stream alone on a GPU with neural accelerators.
constexpr uint32_t kDefaultProposals = 7;
constexpr uint32_t kMaxDispatches = kStepsPerBuffer * 9 * 16; // of a command buffer

MTLSize lanes() { return MTLSizeMake(TS_LANES, 1, 1); }
MTLSize splitLanes() { return MTLSizeMake(TS_SPLITS * TS_LANES, 1, 1); }

} // namespace

Decoder::Layer Decoder::loadLayer(const Safetensors &weights, const std::string &p, uint32_t cache,
                                  bool norms) {
  const auto &d = config_;
  const uint64_t W = d.width, kv = uint64_t(d.kvHeads) * d.headDim;
  const auto floats = [&](const std::string &name, std::vector<uint64_t> shape) {
    return weights.get(p + name + ".weight", shape).floats();
  };
  const auto project = [&](std::vector<std::vector<float>> matrices, uint32_t inputs,
                           const std::string &norm = {}) {
    return makeProjection(gpu_, matrices, inputs, format_,
                          norms && !norm.empty() ? floats(norm, {W}) : std::vector<float>{}, d.eps);
  };
  const auto headNorms = [&](std::initializer_list<const char *> names) {
    std::vector<uint16_t> all;
    for (const char *name : names)
      for (float value : floats(name, {d.headDim})) all.push_back(bf16FromFloat(value));
    return gpu_.buffer(all.data(), all.size() * 2);
  };
  Layer layer;
  layer.cache = cache;
  layer.selfQkv =
      project({floats("self_attention.q_proj", {W, W}), floats("self_attention.k_proj", {kv, W}),
               floats("self_attention.v_proj", {kv, W})},
              d.width, "self_norm");
  layer.selfOut = project({floats("self_attention.o_proj", {W, W})}, d.width);
  layer.crossQuery = project({floats("cross_attention.q_proj", {W, W})}, d.width, "cross_norm");
  layer.crossOut = project({floats("cross_attention.o_proj", {W, W})}, d.width);
  layer.gate = project({floats("ffn.gate_proj", {d.inner, W}), floats("ffn.up_proj", {d.inner, W})},
                       d.width, "ffn_norm");
  layer.down = project({floats("ffn.down_proj", {W, d.inner})}, d.inner);
  layer.selfNorms = headNorms({"self_attention.q_norm", "self_attention.k_norm"});
  layer.crossNorm = headNorms({"cross_attention.q_norm"});
  return layer;
}

Decoder::Decoder(Gpu &gpu, const DecoderConfig &config, const Safetensors &weights,
                 const std::string &prefix, WeightFormat format)
    : gpu_(gpu), config_(config), format_(format) {
  const auto &d = config;
  for (uint32_t l = 0; l < d.layers; ++l)
    layers_.push_back(loadLayer(weights, prefix + "layers." + std::to_string(l) + ".", l, true));
  const TensorView &table =
      weights.get(prefix + "embedding.token_embedding.weight", {d.vocabulary, d.width});
  embedding_ = gpu.buffer(table.bytes.data(), table.bytes.size());
  const std::vector<float> head[] = {table.floats()};
  head_ = makeProjection(gpu, head, d.width, format);
  norm_ =
      gpu.buffer(weights.get(prefix + "final_norm.weight", {d.width}).bytes.data(), d.width * 2);

  rope_ = gpu.buffer(uint64_t(kCachePositions) * d.headDim / 2 * 8);
  auto *angles = static_cast<float *>(rope_.contents);
  for (uint32_t t = 0; t < kCachePositions; ++t)
    for (uint32_t i = 0; i < d.headDim / 2; ++i) {
      const float frequency = float(1.0 / std::pow(d.ropeTheta, double(2 * i) / d.headDim));
      *angles++ = std::cos(float(t) * frequency);
      *angles++ = std::sin(float(t) * frequency);
    }
}

void Decoder::setDraft(const DraftConfig &config, const Safetensors &weights, uint32_t proposals) {
  const auto &d = config_;
  const auto copy = [&](const std::string &name, std::vector<uint64_t> shape) {
    const TensorView &view = weights.get(name, shape);
    if (view.dtype != "BF16") throw std::runtime_error("the draft's " + name + " is not BF16");
    return gpu_.buffer(view.bytes.data(), view.bytes.size());
  };
  if (proposals > config.proposals)
    throw std::invalid_argument("this draft proposes at most " + std::to_string(config.proposals) +
                                " tokens at a time");
  Draft draft;
  draft.config = config;
  draft.proposals = proposals ? proposals : std::min(kDefaultProposals, config.proposals);
  const uint64_t W = d.width, kv = uint64_t(d.kvHeads) * d.headDim;
  const std::vector<float> contextNorm = weights.get("hidden_norm.weight", {W}).floats();
  for (uint32_t j = 0; j < config.targetLayers.size(); ++j) {
    const std::string at = "layers." + std::to_string(j) + ".";
    const auto conv = [&](const char *name, const char *norm) {
      const std::string root = "convs." + std::to_string(j) + "." + name + ".";
      const std::vector<float> dynamic[] = {
          weights.get(root + "kernel_projection.weight", {4 * W / TS_CONV_GROUP, W}).floats()};
      return Conv{copy(at + norm + ".weight", {W}), copy(root + "base_kernel", {2, 2, W}),
                  makeProjection(gpu_, dynamic, d.width, format_,
                                 weights.get(at + norm + ".weight", {W}).floats(), d.eps)};
    };
    const std::vector<float> context[] = {
        weights.get(at + "self_attention.k_proj.weight", {kv, W}).floats(),
        weights.get(at + "self_attention.v_proj.weight", {kv, W}).floats()};
    draft.layers.push_back({loadLayer(weights, at, d.layers + j, false), config.targetLayers[j],
                            makeProjection(gpu_, context, d.width, format_, contextNorm, d.eps),
                            conv("self", "self_norm"), conv("cross", "cross_norm"),
                            conv("ffn", "ffn_norm")});
  }
  // fc takes the context layers' outputs side by side: a matrix for each.
  const uint64_t sources = config.contextLayers.size();
  const std::vector<float> fc = weights.get("fc.weight", {W, sources * W}).floats();
  for (uint64_t i = 0; i < sources; ++i) {
    std::vector<float> part[] = {std::vector<float>(W * W)};
    for (uint64_t row = 0; row < W; ++row)
      std::copy_n(&fc[(row * sources + i) * W], W, &part[0][row * W]);
    draft.fuse.push_back(makeProjection(gpu_, part, d.width, format_));
  }
  const std::vector<float> gate[] = {
      weights.get("selector.gate_proj.weight", {config.rank, d.width}).floats()};
  draft.gate = makeProjection(gpu_, gate, d.width, format_);
  draft.mask = copy("mask_embed", {d.width});
  draft.norm = copy("final_norm.weight", {d.width});
  draft.previous = copy("selector.prev_embed", {d.vocabulary, config.rank});
  draft.next = copy("selector.next_embed", {d.vocabulary, config.rank});
  draft_ = std::move(draft);
  streams_ = 0; // the work buffers' sizes depend on the draft
}

uint32_t Decoder::cacheLayers() const {
  return uint32_t(layers_.size() + (draft_ ? draft_->layers.size() : 0));
}

std::vector<Decoder::StreamBuffer> Decoder::streamBuffers() {
  const auto &d = config_;
  const uint64_t self = uint64_t(cacheLayers()) * d.kvHeads * kCachePositions * d.headDim * 4;
  const uint64_t cross = uint64_t(d.layers) * d.heads * d.crossRows * d.headDim * 2;
  // Whole tiles of 8 rows, for the projections.
  const uint64_t rows = (std::max(kPromptRows, 1 + (draft_ ? draft_->proposals : 0)) + 7) / 8 * 8;
  std::vector<StreamBuffer> buffers = {
      {&selfKeys_, self},
      {&selfValues_, self},
      {&crossKeys_, cross},
      {&crossValues_, cross},
      {&x_, rows * d.width * 4},
      {&qkv_, rows * (d.heads + 2 * d.kvHeads) * d.headDim * 4},
      {&mixed_, rows * d.width * 4},
      {&inner_, rows * d.inner * 4},
      {&hidden_, rows * d.width * 4},
      {&candidates_, rows * d.vocabulary / argmaxColumns(head_) * 8},
      {&table_, rows * sizeof(DecoderRow)},
      {&tokens_, rows * 4},
      {&outputs_, uint64_t(kMaxPositions) * 4},
      {&ended_, 4},
      {&counts_, sizeof(StreamCounts)},
  };
  if (draft_)
    buffers.insert(buffers.end(), {{&fused_, rows * d.width * 4},
                                   {&convolved_, rows * d.width * 4},
                                   {&dynamic_, rows * d.width * 4 / TS_CONV_GROUP * 4},
                                   {&draftHidden_, rows * d.width * 4},
                                   {&logits_, rows * d.vocabulary * 4},
                                   {&gates_, rows * draft_->config.rank * 4},
                                   {&top_, rows * draft_->config.candidates * 8}});
  return buffers;
}

uint64_t Decoder::streamBytes() {
  uint64_t bytes = 0;
  for (const StreamBuffer &each : streamBuffers()) bytes += each.bytes;
  return bytes;
}

void Decoder::reserve(uint32_t streams) {
  if (streams <= streams_) return;
  const std::vector<StreamBuffer> buffers = streamBuffers();
  for (const StreamBuffer &each : buffers) *each.buffer = nil; // before the larger ones
  streams_ = 0;
  for (const StreamBuffer &each : buffers) *each.buffer = gpu_.buffer(each.bytes * streams);
  if (!dispatches_) dispatches_ = gpu_.buffer(uint64_t(2) * kMaxDispatches * 12);
  streams_ = streams;
}

Slice Decoder::crossKeys(uint32_t stream) const {
  return {crossKeys_, crossKeys_.length / streams_ * stream};
}
Slice Decoder::crossValues(uint32_t stream) const {
  return {crossValues_, crossValues_.length / streams_ * stream};
}

void Decoder::recordSelfAttention(Recorder &r, const Layer &layer, id<MTLBuffer> input,
                                  uint32_t rows, uint32_t run, id<MTLBuffer> table, bool wholeRun,
                                  bool overlap) {
  const auto &d = config_;
  const uint32_t tile = run > 1 ? TS_ATTENTION_ROWS : 1;
  const uint32_t groups = rows / run * ((run + tile - 1) / tile);
  const uint32_t each = d.kvHeads * kCachePositions * d.headDim;
  const DecoderAttentionParams params{rows,
                                      d.heads,
                                      d.kvHeads,
                                      d.headDim,
                                      kCachePositions,
                                      each * cacheLayers(),
                                      each * layer.cache,
                                      run,
                                      wholeRun,
                                      d.eps};
  recordMatvec(r, gpu_, layer.selfQkv, Matvec::Store, input, qkv_, rows, overlap);
  r.dispatch(gpu_.pipeline("self_prepare"),
             {qkv_, layer.selfNorms, rope_, selfKeys_, selfValues_, table}, params, 6,
             {MTLSizeMake(d.heads + 2 * d.kvHeads, rows, 1), lanes()});
  r.dispatch(gpu_.pipeline(run > 1 ? "self_attention_4" : "self_attention_1"),
             {qkv_, selfKeys_, selfValues_, mixed_, table}, params, 5,
             {MTLSizeMake(d.heads, groups, 1), splitLanes()});
}

void Decoder::recordCrossAttention(Recorder &r, const Layer &layer, uint32_t cache,
                                   id<MTLBuffer> input, uint32_t rows, uint32_t run,
                                   id<MTLBuffer> table) {
  const auto &d = config_;
  const uint32_t tile = run > 1 ? TS_ATTENTION_ROWS : 1;
  const uint32_t groups = rows / run * ((run + tile - 1) / tile);
  const uint32_t each = d.heads * d.crossRows * d.headDim;
  const DecoderAttentionParams params{
      rows,         d.heads, d.heads, d.headDim, d.crossRows, each * d.layers,
      each * cache, run,     false,   d.eps};
  recordMatvec(r, gpu_, layer.crossQuery, Matvec::Store, input, qkv_, rows);
  r.dispatch(gpu_.pipeline(run > 1 ? "cross_attention_4" : "cross_attention_1"),
             {qkv_, crossKeys_, crossValues_, mixed_, table, {}, layer.crossNorm}, params, 5,
             {MTLSizeMake(d.heads, groups, 1), splitLanes()});
}

void Decoder::recordNorm(Recorder &r, id<MTLBuffer> weight, Slice from, id<MTLBuffer> to,
                         uint32_t rows) {
  r.dispatch(gpu_.pipeline("final_norm"), {from, weight, to},
             NormParams{rows, config_.width, config_.eps}, 3, {MTLSizeMake(rows, 1, 1), lanes()});
}

void Decoder::recordTarget(Recorder &r, uint32_t rows, uint32_t run, uint32_t outputs,
                           id<MTLBuffer> table, id<MTLBuffer> tokens) {
  const auto &d = config_;
  r.dispatch(gpu_.pipeline("embed"), {embedding_, tokens, x_}, d.width / 4, 3,
             {MTLSizeMake(d.width / 128, rows, 1), lanes()});
  bool fused = false, overlap = false;
  for (uint32_t l = 0; l < layers_.size(); ++l) {
    const Layer &layer = layers_[l];
    recordSelfAttention(r, layer, x_, rows, run, table, false, overlap);
    recordMatvec(r, gpu_, layer.selfOut, Matvec::Residual, mixed_, x_, rows);
    recordCrossAttention(r, layer, l, x_, rows, run, table);
    recordMatvec(r, gpu_, layer.crossOut, Matvec::Residual, mixed_, x_, rows);
    recordMatvec(r, gpu_, layer.gate, Matvec::Swiglu, x_, inner_, rows);
    recordMatvec(r, gpu_, layer.down, Matvec::Residual, inner_, x_, rows);
    overlap = false;
    for (size_t i = 0; draft_ && i < draft_->fuse.size(); ++i)
      if (draft_->config.contextLayers[i] == l) {
        recordMatvec(r, gpu_, draft_->fuse[i], fused ? Matvec::Residual : Matvec::Store, x_, fused_,
                     rows);
        fused = overlap = true; // the next layer starts by reading x_ too
      }
  }
  recordNorm(r, norm_, {x_, uint64_t(rows - outputs) * d.width * 4}, hidden_, outputs);
  recordMatvec(r, gpu_, head_, Matvec::Argmax, hidden_, candidates_, outputs);
  if (draft_) recordContext(r, rows, table);
}

void Decoder::recordContext(Recorder &r, uint32_t rows, id<MTLBuffer> table) {
  // Rows of rejected proposals too: the draft's next block overwrites them.
  const auto &d = config_;
  const uint32_t each = d.kvHeads * kCachePositions * d.headDim;
  for (const DraftLayer &layer : draft_->layers) {
    const DecoderAttentionParams params{rows,
                                        0,
                                        d.kvHeads,
                                        d.headDim,
                                        kCachePositions,
                                        each * cacheLayers(),
                                        each * layer.layer.cache,
                                        1,
                                        false,
                                        d.eps};
    recordMatvec(r, gpu_, layer.context, Matvec::Store, fused_, qkv_, rows);
    r.dispatch(gpu_.pipeline("self_prepare"),
               {qkv_, layer.layer.selfNorms, rope_, selfKeys_, selfValues_, table}, params, 6,
               {MTLSizeMake(2 * d.kvHeads, rows, 1), lanes()});
  }
}

void Decoder::recordDraft(Recorder &r, uint32_t slots) {
  const auto &d = config_;
  const Draft &draft = *draft_;
  const uint32_t run = 1 + draft.proposals, rows = slots * run;
  const DraftParams params{slots,        draft.proposals,         d.width,
                           d.vocabulary, draft.config.candidates, draft.config.rank,
                           d.eps};
  r.dispatch(gpu_.pipeline("draft_rows"), {embedding_, draft.mask, tokens_, x_}, params, 4,
             {MTLSizeMake(d.width / 128, rows, 1), lanes()});
  const auto before = [&](const Conv &conv) {
    recordMatvec(r, gpu_, conv.dynamic, Matvec::Store, x_, dynamic_, rows);
    r.dispatch(gpu_.pipeline("draft_conv_in"), {x_, conv.norm, conv.base, dynamic_, convolved_},
               DraftConvParams{rows, run, d.width, 0, d.eps}, 5,
               {MTLSizeMake(rows, 1, 1), lanes()});
  };
  const auto after = [&](const Conv &conv, const Projection &out, id<MTLBuffer> from) {
    recordMatvec(r, gpu_, out, Matvec::Store, from, convolved_, rows);
    r.dispatch(gpu_.pipeline("draft_conv_out"), {convolved_, conv.base, dynamic_, x_},
               DraftConvParams{rows, run, d.width, 1, d.eps}, 4,
               {MTLSizeMake(d.width / 128, rows, 1), lanes()});
  };
  for (const DraftLayer &layer : draft.layers) {
    before(layer.self);
    recordSelfAttention(r, layer.layer, convolved_, rows, run, table_, true);
    after(layer.self, layer.layer.selfOut, mixed_);
    before(layer.crossed);
    recordCrossAttention(r, layer.layer, layer.cross, convolved_, rows, run, table_);
    after(layer.crossed, layer.layer.crossOut, mixed_);
    before(layer.ffn);
    recordMatvec(r, gpu_, layer.layer.gate, Matvec::Swiglu, convolved_, inner_, rows);
    after(layer.ffn, layer.layer.down, inner_);
  }
  recordNorm(r, draft.norm, x_, draftHidden_, rows);
  recordMatvec(r, gpu_, head_, Matvec::Store, draftHidden_, logits_, rows);
  recordMatvec(r, gpu_, draft.gate, Matvec::Store, draftHidden_, gates_, rows, true);
  r.dispatch(gpu_.pipeline("top_candidates"), {logits_, top_}, params, 2,
             {MTLSizeMake(rows, 1, 1), MTLSizeMake(512, 1, 1)});
  r.dispatch(gpu_.pipeline("propose"), {top_, gates_, draft.previous, draft.next, tokens_}, params,
             5, {MTLSizeMake(slots, 1, 1), lanes()});
}

void Decoder::recordCommit(Recorder &r, uint32_t slots, uint32_t checked, uint32_t dispatches) {
  r.dispatch(gpu_.pipeline("commit"),
             {candidates_, table_, tokens_, outputs_, ended_, dispatches_, {}, counts_},
             CommitParams{slots, config_.vocabulary / argmaxColumns(head_),
                          draft_ ? draft_->proposals : 0, checked, config_.eos, kMaxPositions,
                          kMaxPositions, dispatches},
             6, {MTLSizeMake(1, 1, 1), lanes()});
}

double Decoder::greedy(std::span<const uint32_t> prompt, std::vector<Stream> &streams) {
  const uint32_t count = uint32_t(streams.size()), length = uint32_t(prompt.size());
  if (count == 0) return 0;
  if (count > streams_ || length > kPromptRows) throw std::logic_error("decoder is too small");
  const uint32_t proposals = draft_ ? draft_->proposals : 0, width = 1 + proposals;
  std::memset(ended_.contents, 0, count * 4);
  std::memset(counts_.contents, 0, count * sizeof(StreamCounts));
  const auto *ended = static_cast<const uint32_t *>(ended_.contents);
  auto *table = static_cast<DecoderRow *>(table_.contents);
  auto *tokens = static_cast<uint32_t *>(tokens_.contents);

  // The prompt, position by position, so that its last rows are the streams'
  // last tokens. The table starts at that position, for the first commit.
  id<MTLBuffer> promptTable = gpu_.buffer(uint64_t(count) * length * sizeof(DecoderRow));
  id<MTLBuffer> promptTokens = gpu_.buffer(uint64_t(count) * length * 4);
  for (uint32_t s = 0; s < count; ++s) {
    for (uint32_t p = 0; p < length; ++p) {
      static_cast<DecoderRow *>(promptTable.contents)[p * count + s] = {s, p,
                                                                        streams[s].encoderRows, 0};
      static_cast<uint32_t *>(promptTokens.contents)[p * count + s] = prompt[p];
    }
    for (uint32_t k = 0; k < width; ++k)
      table[s * width + k] = {s, length - 1, streams[s].encoderRows, 0};
  }

  uint32_t perStep = uint32_t(layers_.size()) * 9 + 4;
  if (draft_) perStep += uint32_t(draft_->layers.size() * (2 + 18) + draft_->fuse.size()) + 6;
  std::deque<id<MTLCommandBuffer>> flights;
  uint32_t live = count, recorded = 0, half = 0;
  double first = 0, last = 0;
  const auto submit = [&](bool prefill) {
    @autoreleasepool {
      id<MTLCommandBuffer> commands = gpu_.commands();
      {
        Recorder r(commands);
        if (prefill) {
          recordTarget(r, count * length, 1, count, promptTable, promptTokens);
          recordCommit(r, count, 0, 0);
        }
        // The two halves serve the command buffers in flight in turn, and the
        // last stream's end empties both. A pass fills one position at least.
        r.indirect({dispatches_, uint64_t(half) * kMaxDispatches * 12});
        half ^= 1;
        const uint32_t steps = std::min(draft_ ? kDraftStepsPerBuffer : kStepsPerBuffer,
                                        kMaxPositions - length - recorded);
        for (uint32_t i = 0; i < steps; ++i) {
          if (draft_) recordDraft(r, live);
          recordTarget(r, live * width, width, live * width, table_, tokens_);
          recordCommit(r, live, proposals, 2 * kMaxDispatches);
        }
        if (r.entries() != perStep * steps) throw std::logic_error("dispatch count");
        recorded += steps;
      }
      [commands commit];
      flights.push_back(commands);
    }
  };
  submit(true);
  while (!flights.empty()) {
    // One stream's command buffers overlap, to keep the GPU busy; with
    // several, ended streams are dropped between buffers instead.
    if (count == 1 && flights.size() < 2 && recorded + length < kMaxPositions) submit(false);
    id<MTLCommandBuffer> commands = flights.front();
    flights.pop_front();
    await(commands);
    if (first == 0) first = commands.GPUStartTime;
    last = commands.GPUEndTime;
    if (count == 1) {
      if (ended[0]) break;
      continue;
    }
    uint32_t kept = 0;
    for (uint32_t slot = 0; slot < live; ++slot) {
      if (ended[table[slot * width].stream]) continue;
      std::copy_n(table + slot * width, width, table + kept * width);
      tokens[kept++ * width] = tokens[slot * width];
    }
    live = kept;
    if (live) submit(false);
  }
  for (id<MTLCommandBuffer> commands : flights) await(commands); // it was emptied
  for (uint32_t s = 0; s < count; ++s) {
    const uint32_t *stream =
        static_cast<const uint32_t *>(outputs_.contents) + uint64_t(s) * kMaxPositions;
    uint32_t end = ended[s];
    if (stream[end] != config_.eos) {
      streams[s].truncated = true;
      ++end;
    }
    streams[s].tokens.assign(stream + length, stream + end);
    streams[s].counts = static_cast<const StreamCounts *>(counts_.contents)[s];
  }
  return (last - first) * 1e3;
}

} // namespace tsplash::nn
