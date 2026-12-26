// Checks a draft pass against the reference tensors a draft ships in
// parity.safetensors (cohere-transcribe-2.0-dflash, docs/draft-format.md).
//
//   build/draft_tests MODEL DRAFT

#include "cohere/decoder.hpp"
#include "cohere/encoder.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace tsplash::cohere {

struct DecoderProbe {
  Decoder &decoder;
  Gpu &gpu;

  // Returns whether the case passed.
  // Quantised weights may pick another of two close proposals.
  bool check(const Safetensors &parity, const std::string &name, double tolerance, bool exact) {
    const auto &d = decoder.config_.decoder;
    const Decoder::Draft &draft = *decoder.draft_;
    const auto integer = [&](const char *key, size_t i = 0) {
      int32_t value;
      std::memcpy(&value, parity.get(name + key).bytes.data() + i * 4, 4);
      return uint32_t(value);
    };
    const uint32_t anchor = integer("anchor_id"), position = integer("anchor_position");
    uint32_t frames = 0;
    for (size_t j = 0; j < draft.layers.size(); ++j) {
      const std::string layer = std::to_string(j);
      const uint64_t cache = draft.layers[j].cache;
      const auto k = parity.get(name + "self_k." + layer, {d.kvHeads, position, 128}).floats();
      const auto v = parity.get(name + "self_v." + layer, {d.kvHeads, position, 128}).floats();
      for (uint64_t h = 0; h < d.kvHeads; ++h) {
        const uint64_t at = (cache * d.kvHeads + h) * kCachePositions * 128;
        const uint64_t from = h * position * 128, bytes = uint64_t(position) * 128 * 4;
        std::memcpy(static_cast<float *>(decoder.selfKeys_.contents) + at, &k[from], bytes);
        std::memcpy(static_cast<float *>(decoder.selfValues_.contents) + at, &v[from], bytes);
      }
      const auto ck = parity.get(name + "cross_k." + layer).floats();
      const auto cv = parity.get(name + "cross_v." + layer).floats();
      frames = uint32_t(parity.get(name + "cross_k." + layer).shape[1]);
      for (uint64_t h = 0; h < d.heads; ++h)
        for (uint64_t i = 0; i < uint64_t(frames) * 128; ++i) {
          const uint64_t at = (cache * d.heads + h) * kEncoderCapacity * 128 + i;
          static_cast<__fp16 *>(decoder.crossKeys_.contents)[at] = ck[h * frames * 128 + i];
          static_cast<uint16_t *>(decoder.crossValues_.contents)[at] =
              bf16FromFloat(cv[h * frames * 128 + i]);
        }
    }
    const auto hidden = parity.get(name + "target_hidden", {d.width}).floats();
    std::memcpy(decoder.hidden_.contents, hidden.data(), d.width * 4);
    static_cast<uint32_t *>(decoder.hiddenRows_.contents)[0] = 0;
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
    const auto *got = static_cast<const float *>(decoder.draftHidden_.contents);
    const auto *top = static_cast<const float *>(decoder.logits_.contents);
    const uint32_t C = draft.config.candidates;
    double worst = 0, worstLogit = 0;
    uint32_t sameTop = 0, sameProposals = 0;
    for (uint32_t s = 0; s < draft.proposals; ++s) {
      double error = 0, size = 0;
      for (uint32_t i = 0; i < d.width; ++i) {
        const double a = want[s * d.width + i], b = got[s * d.width + i];
        error += (a - b) * (a - b);
        size += a * a;
      }
      worst = std::max(worst, std::sqrt(error / size));
      for (uint32_t c = 0; c < C; ++c)
        worstLogit = std::max(
            worstLogit, double(std::fabs(top[s * d.vocabulary +
                                             integer("candidate_ids", s * C + c)] -
                                         logits[s * C + c])));
      uint32_t best;
      std::memcpy(&best, static_cast<const uint32_t *>(decoder.top_.contents) + s * C * 2 + 1, 4);
      sameTop += best == integer("candidate_ids", s * C);
      sameProposals += tokens[1 + s] == integer("proposal", s);
    }
    const bool passed = worst <= tolerance && (!exact || sameProposals == draft.proposals);
    std::printf("%s %s hidden state off by %.2e at most, logits by %.3f; best candidate %u/%u, "
                "proposals %u/%u\n",
                passed ? "ok  " : "FAIL", name.c_str(), worst, worstLogit, sameTop,
                draft.proposals, sameProposals, draft.proposals);
    return passed;
  }
};

} // namespace tsplash::cohere

int main(int argc, char **argv) {
  using namespace tsplash;
  using namespace tsplash::cohere;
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
      const Config config = readConfig(model / "config.json");
      const Safetensors weights(model / "model.safetensors");
      const Safetensors draft(path / "model.safetensors"), parity(path / "parity.safetensors");
      Decoder decoder(gpu, config, weights, format);
      decoder.setDraft(readDraftConfig(path / "config.json", config), draft, 31);
      decoder.reserve(1);
      DecoderProbe probe{decoder, gpu};
      for (const char *name : {"first.", "middle."})
        passed &= probe.check(parity, name, int8 ? 5e-2 : 1e-2, !int8);
    }
    return passed ? 0 : 1;
  }
}
