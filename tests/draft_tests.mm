// Checks a draft's context and a draft pass against the reference tensors it ships in
// parity.safetensors (cohere-transcribe-2.0-dflash, docs/draft-format.md).
//
//   build/draft_tests MODEL DRAFT

#include "cohere/config.hpp"
#include "nn/decoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace tsplash::nn {

struct DecoderProbe {
  Decoder &decoder;
  Gpu &gpu;

  static double distance(const float *want, const float *got, uint64_t count) {
    double error = 0, size = 0;
    for (uint64_t i = 0; i < count; ++i) {
      error += std::pow(double(want[i]) - got[i], 2);
      size += double(want[i]) * want[i];
    }
    return std::sqrt(error / size);
  }

  // The draft's keys and values of the tokens so far, eight at a time.
  void fillContext(const Safetensors &parity, const std::string &name, uint32_t position) {
    const uint32_t width = decoder.config_.width;
    const auto &fuse = decoder.draft_->fuse;
    std::vector<std::vector<float>> outputs;
    for (size_t i = 0; i < fuse.size(); ++i)
      outputs.push_back(
          parity.get(name + "target_output." + std::to_string(i), {position, width}).floats());
    for (uint32_t at = 0; at < position; at += 8) {
      const uint32_t rows = std::min(8U, position - at);
      for (uint32_t r = 0; r < rows; ++r)
        static_cast<DecoderRow *>(decoder.table_.contents)[r] = {0, at + r, 0, 0};
      for (size_t i = 0; i < fuse.size(); ++i) {
        std::memcpy(decoder.x_.contents, &outputs[i][uint64_t(at) * width],
                    uint64_t(rows) * width * 4);
        id<MTLCommandBuffer> commands = gpu.commands();
        {
          Recorder recorder(commands);
          recordMatvec(recorder, gpu, fuse[i], i ? Matvec::Residual : Matvec::Store, decoder.x_,
                       decoder.fused_, rows);
          if (i + 1 == fuse.size()) decoder.recordContext(recorder, rows, decoder.table_);
        }
        finish(commands);
      }
    }
  }

  // Returns whether the case passed.
  // Quantised weights may pick another of two close proposals.
  bool check(const Safetensors &parity, const std::string &name, double tolerance, bool exact) {
    const auto &d = decoder.config_;
    const Decoder::Draft &draft = *decoder.draft_;
    const auto integer = [&](const char *key, size_t i = 0) {
      int32_t value;
      std::memcpy(&value, parity.get(name + key).bytes.data() + i * 4, 4);
      return uint32_t(value);
    };
    const uint32_t anchor = integer("anchor_id"), position = integer("anchor_position");
    uint32_t frames = 0;
    fillContext(parity, name, position);
    double worstContext = 0;
    for (size_t j = 0; j < draft.layers.size(); ++j) {
      const std::string layer = std::to_string(j);
      const uint64_t own = draft.layers[j].layer.cache, cache = draft.layers[j].cross;
      const auto k = parity.get(name + "self_k." + layer, {d.kvHeads, position, 128}).floats();
      const auto v = parity.get(name + "self_v." + layer, {d.kvHeads, position, 128}).floats();
      for (uint64_t h = 0; h < d.kvHeads; ++h) {
        const uint64_t at = (own * d.kvHeads + h) * kCachePositions * 128;
        const uint64_t from = h * position * 128, count = uint64_t(position) * 128;
        worstContext = std::max(
            {worstContext,
             distance(&k[from], static_cast<const float *>(decoder.selfKeys_.contents) + at, count),
             distance(&v[from], static_cast<const float *>(decoder.selfValues_.contents) + at,
                      count)});
      }
      const auto ck = parity.get(name + "cross_k." + layer).floats();
      const auto cv = parity.get(name + "cross_v." + layer).floats();
      frames = uint32_t(parity.get(name + "cross_k." + layer).shape[1]);
      for (uint64_t h = 0; h < d.heads; ++h)
        for (uint64_t i = 0; i < uint64_t(frames) * 128; ++i) {
          const uint64_t at = (cache * d.heads + h) * d.crossRows * 128 + i;
          static_cast<__fp16 *>(decoder.crossKeys_.contents)[at] = ck[h * frames * 128 + i];
          static_cast<uint16_t *>(decoder.crossValues_.contents)[at] =
              bf16FromFloat(cv[h * frames * 128 + i]);
        }
    }
    auto *tokens = static_cast<uint32_t *>(decoder.tokens_.contents);
    tokens[0] = anchor;
    for (uint32_t i = 0; i <= draft.proposals; ++i)
      static_cast<DecoderRow *>(decoder.table_.contents)[i] = {0, position + i, frames, 0};
    id<MTLCommandBuffer> commands = gpu.commands();
    {
      Recorder recorder(commands);
      decoder.recordDraft(recorder, 1);
    }
    finish(commands);

    const auto want = parity.get(name + "hidden", {draft.config.proposals, d.width}).floats();
    const auto logits = parity.get(name + "candidate_logits").floats();
    // After the row of the last token.
    const auto *got = static_cast<const float *>(decoder.draftHidden_.contents) + d.width;
    const auto *top = static_cast<const float *>(decoder.logits_.contents) + d.vocabulary;
    const uint32_t C = draft.config.candidates;
    double worst = 0, worstLogit = 0;
    uint32_t sameTop = 0, sameProposals = 0;
    for (uint32_t s = 0; s < draft.proposals; ++s) {
      worst = std::max(worst, distance(&want[s * d.width], got + s * d.width, d.width));
      for (uint32_t c = 0; c < C; ++c)
        worstLogit =
            std::max(worstLogit,
                     double(std::fabs(top[s * d.vocabulary + integer("candidate_ids", s * C + c)] -
                                      logits[s * C + c])));
      uint32_t best;
      std::memcpy(&best, static_cast<const uint32_t *>(decoder.top_.contents) + (1 + s) * C * 2 + 1,
                  4);
      sameTop += best == integer("candidate_ids", s * C);
      sameProposals += tokens[1 + s] == integer("proposal", s);
    }
    const bool passed = worst <= tolerance && worstContext <= tolerance &&
                        (!exact || sameProposals == draft.proposals);
    std::printf("%s %s context off by %.2e at most, hidden state by %.2e, logits by %.3f; "
                "best candidate %u/%u, proposals %u/%u\n",
                passed ? "ok  " : "FAIL", name.c_str(), worstContext, worst, worstLogit, sameTop,
                draft.proposals, sameProposals, draft.proposals);
    return passed;
  }
};

} // namespace tsplash::nn

int main(int argc, char **argv) {
  using namespace tsplash;
  using namespace tsplash::nn;
  if (argc != 3) {
    std::fprintf(stderr, "usage: draft_tests MODEL DRAFT\n");
    return 2;
  }
  @autoreleasepool {
    const std::filesystem::path model = argv[1], path = argv[2];
    bool passed = true;
    for (WeightFormat format : {WeightFormat::Bf16, WeightFormat::Int8}) {
      const bool int8 = format == WeightFormat::Int8;
      std::printf("%s\n", int8 ? "int8" : "bf16");
      Gpu gpu;
      const DecoderConfig config = cohere::readConfig(model / "config.json").decoder;
      const Safetensors weights(model / "model.safetensors");
      const Safetensors draft(path / "model.safetensors"), parity(path / "parity.safetensors");
      Decoder decoder(gpu, config, weights, "transf_decoder._decoder.", format);
      const DraftConfig form =
          readDraftConfig(path / "config.json", "cohere_asr_v2_dflash", config);
      decoder.setDraft(form, draft, form.proposals);
      decoder.reserve(1);
      DecoderProbe probe{decoder, gpu};
      for (const char *name : {"first.", "middle."})
        passed &= probe.check(parity, name, int8 ? 5e-2 : 1e-2, !int8);
    }
    return passed ? 0 : 1;
  }
}
