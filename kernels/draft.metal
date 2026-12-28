// The draft (cohere-transcribe-2.0-dflash, docs/draft-format.md): DFlash 2 and
// cross-attention. A slot's block is its last token's row and one row for each
// proposal. The draft's layers run on decoder.metal's kernels, with keys and
// values of their own: those of the tokens so far come from the target's
// layers' outputs, and the block's lie in the rows after them.

#pragma clang fp reassociate(off) // as in decoder.metal

#include "params.h"
#include <metal_stdlib>

using namespace metal;

// Grid {width / 4 / 32, slots * (1 + proposals)}.
kernel void draft_rows(device const bfloat4 *embedding [[buffer(0)]],
                       device const bfloat4 *mask [[buffer(1)]], // a proposal's row
                       device const uint *tokens [[buffer(2)]],
                       device float4 *output [[buffer(3)]],
                       constant DraftParams &params [[buffer(4)]],
                       uint2 at [[thread_position_in_grid]]) {
  const uint quads = params.width / 4;
  const bool last = at.y % (1 + params.proposals) == 0;
  output[ulong(at.y) * quads + at.x] =
      float4(last ? embedding[ulong(tokens[at.y]) * quads + at.x] : mask[at.x]);
}

// The two-tap convolution around a sublayer: a row and the one before it, each
// times a weight per channel plus one per 16 channels that depends on the row.
// `base` is [stage][tap][width], `dynamic` [row][stage][tap][width / 16].
inline float4 convolve(float4 here,
                       float4 before,
                       uint row,
                       uint quad,
                       device const bfloat4 *base,
                       device const float *dynamic,
                       constant DraftConvParams &params) {
  const uint quads = params.width / 4, groups = params.width / TS_CONV_GROUP;
  device const bfloat4 *fixed = base + params.stage * 2 * quads + quad;
  device const float *moving =
      dynamic + (ulong(row) * 4 + params.stage * 2) * groups + quad / (TS_CONV_GROUP / 4);
  return here * (float4(fixed[0]) + moving[0]) + before * (float4(fixed[quads]) + moving[groups]);
}

// Normalises a sublayer's input rows and convolves them. Grid {rows}, a SIMD group each.
kernel void draft_conv_in(device const float4 *input [[buffer(0)]],
                          device const bfloat4 *norm [[buffer(1)]],
                          device const bfloat4 *base [[buffer(2)]],
                          device const float *dynamic [[buffer(3)]],
                          device float4 *output [[buffer(4)]],
                          constant DraftConvParams &params [[buffer(5)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint quads = params.width / 4;
  const bool first = row % params.run == 0;
  device const float4 *here = input + ulong(row) * quads;
  device const float4 *before = first ? here : here - quads;
  float2 squares = 0.0f;
  for (uint i = lane; i < quads; i += 32)
    squares += float2(dot(here[i], here[i]), dot(before[i], before[i]));
  float2 inverse = rsqrt(simd_sum(squares) / float(params.width) + params.eps);
  if (first) inverse.y = 0.0f;
  for (uint i = lane; i < quads; i += 32) {
    const float4 weight = float4(norm[i]);
    output[ulong(row) * quads + i] =
        convolve(here[i] * inverse.x * weight, before[i] * inverse.y * weight, row, i, base,
                 dynamic, params);
  }
}

// Convolves a sublayer's output rows and adds them to the residual. Grid {width / 4 / 32, rows}.
kernel void draft_conv_out(device const float4 *input [[buffer(0)]],
                           device const bfloat4 *base [[buffer(1)]],
                           device const float *dynamic [[buffer(2)]],
                           device float4 *output [[buffer(3)]],
                           constant DraftConvParams &params [[buffer(4)]],
                           uint2 at [[thread_position_in_grid]]) {
  const uint quads = params.width / 4;
  const ulong here = ulong(at.y) * quads + at.x;
  const float4 before = at.y % params.run == 0 ? float4(0.0f) : input[here - quads];
  output[here] += convolve(input[here], before, at.y, at.x, base, dynamic, params);
}

// The highest logits of a row in descending order. The n highest lie in the n
// blocks of 32 with the highest maxima, so only those are searched. Grid
// {rows} of 512 threads.
constant constexpr uint TopGroups = 16;
constant constexpr uint TopHeld = 16; // values a lane searches at once

// Removes the highest of a SIMD group's values: {value, held index * 32 + lane}.
inline Candidate take_top(thread float (&values)[TopHeld], uint lane) {
  float mine = values[0];
  uint at = 0;
#pragma unroll
  for (uint i = 1; i < TopHeld; ++i)
    if (values[i] > mine) {
      mine = values[i];
      at = i;
    }
  const float top = simd_max(mine);
  const uint winner = simd_min(mine == top ? at * 32 + lane : ~0u);
#pragma unroll
  for (uint i = 0; i < TopHeld; ++i)
    if (winner == i * 32 + lane) values[i] = -INFINITY;
  return {top, winner};
}

kernel void top_candidates(device const float *logits [[buffer(0)]],
                           device Candidate *output [[buffer(1)]], // [row][candidate]
                           constant DraftParams &params [[buffer(2)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint group [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float maxima[TopHeld * 32];
  device const float *in = logits + ulong(row) * params.vocabulary;
  const uint blocks = params.vocabulary / 32;
  for (uint block = group; block < TopHeld * 32; block += TopGroups) {
    const float top = block < blocks ? simd_max(in[block * 32 + lane]) : -INFINITY;
    if (lane == 0) maxima[block] = top;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group != 0) return;
  float values[TopHeld];
#pragma unroll
  for (uint i = 0; i < TopHeld; ++i) values[i] = maxima[i * 32 + lane];
  uint chosen[TopHeld];
  for (uint k = 0; k < params.candidates; ++k) chosen[k] = take_top(values, lane).token;
#pragma unroll
  for (uint i = 0; i < TopHeld; ++i)
    values[i] = i < params.candidates ? in[chosen[i] * 32 + lane] : -INFINITY;
  for (uint k = 0; k < params.candidates; ++k) {
    const Candidate top = take_top(values, lane);
    if (lane == 0)
      output[row * params.candidates + k] = {top.value,
                                             chosen[top.token / 32] * 32 + top.token % 32};
  }
}

// Walks a slot's proposals in order: a candidate's score is its logit plus how
// well it follows the token before. Grid {slots}, a lane a candidate.
kernel void propose(device const Candidate *candidates [[buffer(0)]],
                    device const float4 *gates [[buffer(1)]],     // [slot][1 + proposals][rank]
                    device const bfloat4 *previous [[buffer(2)]], // [token][rank]
                    device const bfloat4 *next [[buffer(3)]],     // [token][rank]
                    device uint *tokens [[buffer(4)]],            // [slot][1 + proposals]
                    constant DraftParams &params [[buffer(5)]],
                    uint slot [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
  const uint quads = params.rank / 4;
  device uint *out = tokens + slot * (1 + params.proposals);
  uint token = out[0];
  for (uint s = 0; s < params.proposals; ++s) {
    const uint row = slot * (1 + params.proposals) + 1 + s;
    float score = -INFINITY;
    uint mine = 0;
    if (lane < params.candidates) {
      const Candidate candidate = candidates[row * params.candidates + lane];
      mine = candidate.token;
      score = candidate.value;
      for (uint i = 0; i < quads; ++i)
        score += dot(float4(previous[token * quads + i]) * gates[row * quads + i],
                     float4(next[mine * quads + i]));
    }
    const uint winner = simd_min(score == simd_max(score) ? lane : 31u);
    token = simd_max(lane == winner ? mine : 0u);
    if (lane == 0) out[1 + s] = token;
  }
}
