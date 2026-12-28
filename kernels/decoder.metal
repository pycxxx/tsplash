// Transformer decoder kernels for a few rows at a time: any mix of streams and
// positions in one dispatch.
//
// A row's result never depends on which rows run beside it: every kernel does
// the same operations in the same order for each row. Speculative decoding
// relies on it to reproduce the tokens of one-row greedy decoding.

// Sums keep their order, so that a row has the same bits at every tile height.
#pragma clang fp reassociate(off)

#include "params.h"
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant bool kNormalize [[function_constant(1)]]; // RMS-normalise the input rows
constant int kKind [[function_constant(2)]];

enum MatvecKind { MatvecStore = 0, MatvecResidual = 1, MatvecSwiglu = 2, MatvecArgmax = 3 };

struct Candidate {
  float value;
  uint token;
};

// Weights are stored in blocks of 32 outputs, a lane's four consecutive inputs
// at [block][input / 4][lane], so that a lane computes one output alone.
// Int8 blocks have a scale per 64 inputs at [block][input / 64][lane].

struct Int8Weights {
  device const char4 *codes;
  device const half *scales;
  template <ushort M>
  void multiply(device const float4 *input,
                uint quads,
                thread const uint (&rows)[M],
                uint block,
                uint lane,
                uint first,
                uint last,
                thread float (&sums)[M]) const {
    device const char4 *w = codes + ulong(block) * quads * TS_LANES + lane;
    constexpr uint Run = TS_QUANT_GROUP / 4;
    const uint groups = quads / Run;
    device const half *s = scales + ulong(block) * groups * TS_LANES + lane;
    for (uint g = first; g < last; ++g) {
      float part[M];
#pragma unroll
      for (ushort r = 0; r < M; ++r) part[r] = 0.0f;
      for (uint i = 0; i < Run; ++i) {
        const float4 value = float4(w[(g * Run + i) * TS_LANES]);
#pragma unroll
        for (ushort r = 0; r < M; ++r)
          part[r] += dot(value, input[ulong(rows[r]) * quads + g * Run + i]);
      }
      const float scale = float(s[g * TS_LANES]);
#pragma unroll
      for (ushort r = 0; r < M; ++r) sums[r] += scale * part[r];
    }
  }
};

struct Bf16Weights {
  device const bfloat4 *codes;
  device const half *scales; // unused
  template <ushort M>
  void multiply(device const float4 *input,
                uint quads,
                thread const uint (&rows)[M],
                uint block,
                uint lane,
                uint first,
                uint last,
                thread float (&sums)[M]) const {
    device const bfloat4 *w = codes + ulong(block) * quads * TS_LANES + lane;
    for (uint i = first * TS_QUANT_GROUP / 4; i < last * TS_QUANT_GROUP / 4; ++i) {
      const float4 value = float4(w[i * TS_LANES]);
#pragma unroll
      for (ushort r = 0; r < M; ++r) sums[r] += dot(value, input[ulong(rows[r]) * quads + i]);
    }
  }
};

inline float inverse_rms(device const float4 *row,
                         uint quads,
                         constant MatvecParams &params,
                         uint lane) {
  float squares = 0.0f;
  for (uint i = lane; i < quads; i += TS_LANES) squares += dot(row[i], row[i]);
  return rsqrt(simd_sum(squares) / float(params.inputs) + params.eps);
}

// Grid {outputs / 32, ceil(rows / M)} of 256 threads: a threadgroup's SIMD
// groups each take an eighth of the inputs, and the first adds the parts in
// order. One long sum a lane would leave most of the GPU waiting on memory.
// (The design of Splash's column tile, docs/internals.md, at 9b9c018a.)
template <typename Weights, typename Code, ushort M>
kernel void matvec(device const float4 *input [[buffer(0)]],
                   device const Code *codes [[buffer(1)]],
                   device const half *scales [[buffer(2)]],
                   device float *output [[buffer(3)]],
                   constant MatvecParams &params [[buffer(4)]],
                   uint2 group [[threadgroup_position_in_grid]],
                   uint split [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]],
                   threadgroup float *parts [[threadgroup(0)]]) { // [split][factor][row][lane]
  const uint quads = params.inputs / 4, groups = params.inputs / TS_QUANT_GROUP;
  const uint first = split * groups / TS_SPLITS, last = (split + 1) * groups / TS_SPLITS;
  const uint column = group.x * TS_LANES + lane;
  const ushort factors = kKind == MatvecSwiglu ? 2 : 1; // the gate, then the other factor
  uint rows[M];
#pragma unroll
  for (ushort r = 0; r < M; ++r) rows[r] = min(group.y * M + r, params.rows - 1);
  const Weights weights{codes, scales};
  for (ushort f = 0; f < factors; ++f) {
    float sums[M];
#pragma unroll
    for (ushort r = 0; r < M; ++r) sums[r] = 0.0f;
    weights.template multiply<M>(input, quads, rows, group.x + f * params.outputs / TS_LANES, lane,
                                 first, last, sums);
#pragma unroll
    for (ushort r = 0; r < M; ++r)
      parts[((split * factors + f) * M + r) * TS_LANES + lane] = sums[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (split != 0) return;
#pragma unroll
  for (ushort r = 0; r < M; ++r) {
    const uint row = group.y * M + r;
    if (row >= params.rows) break;
    float totals[2] = {0.0f, 0.0f};
    for (ushort f = 0; f < factors; ++f)
      for (uint i = 0; i < TS_SPLITS; ++i)
        totals[f] += parts[((i * factors + f) * M + r) * TS_LANES + lane];
    const float inverse =
        kNormalize ? inverse_rms(input + ulong(row) * quads, quads, params, lane) : 1.0f;
    float value = totals[0] * inverse;
    if (kKind == MatvecSwiglu) value = totals[1] * inverse * (value / (1.0f + exp(-value)));
    device float *out = output + ulong(row) * params.outputs + column;
    if (kKind == MatvecResidual) value += *out;
    *out = value;
  }
}

// The largest of 128 outputs a threadgroup, the first among equals. Grid
// {outputs / 128, ceil(rows / M)} of 128 threads.
template <typename Weights, typename Code, ushort M>
kernel void matvec_argmax(device const float4 *input [[buffer(0)]],
                          device const Code *codes [[buffer(1)]],
                          device const half *scales [[buffer(2)]],
                          device Candidate *output [[buffer(3)]],
                          constant MatvecParams &params [[buffer(4)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint simd_group [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          threadgroup Candidate *best [[threadgroup(0)]]) {
  const uint quads = params.inputs / 4;
  const uint block = group.x * TS_BLOCKS_PER_GROUP + simd_group;
  uint rows[M];
  float sums[M];
#pragma unroll
  for (ushort r = 0; r < M; ++r) {
    rows[r] = min(group.y * M + r, params.rows - 1);
    sums[r] = 0.0f;
  }
  const Weights weights{codes, scales};
  weights.template multiply<M>(input, quads, rows, block, lane, 0, params.inputs / TS_QUANT_GROUP,
                               sums);
#pragma unroll
  for (ushort r = 0; r < M; ++r) {
    // The normalisation scales a row's logits alike; it matters to a selector
    // that adds to them.
    const float value =
        kNormalize ? sums[r] * inverse_rms(input + ulong(rows[r]) * quads, quads, params, lane)
                   : sums[r];
    const float top = simd_max(value);
    const uint token = simd_min(value == top ? block * TS_LANES + lane : ~0u);
    if (lane == 0) best[simd_group * M + r] = {top, token};
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group != 0 || lane >= M || group.y * M + lane >= params.rows) return;
  Candidate top = best[lane];
  for (uint i = 1; i < TS_BLOCKS_PER_GROUP; ++i) {
    const Candidate other = best[i * M + lane];
    if (other.value > top.value) top = other;
  }
  output[(group.y * M + lane) * (params.outputs / (TS_LANES * TS_BLOCKS_PER_GROUP)) + group.x] =
      top;
}

#define MATVEC(format, weights, code, m)                                                           \
  template [[host_name("matvec_" format "_" #m)]] kernel void matvec<weights, code, m>(            \
      device const float4 *, device const code *, device const half *, device float *,             \
      constant MatvecParams &, uint2, uint, uint, threadgroup float *);                            \
  template [[host_name("matvec_argmax_" format "_" #m)]] kernel void                               \
  matvec_argmax<weights, code, m>(device const float4 *, device const code *, device const half *, \
                                  device Candidate *, constant MatvecParams &, uint2, uint, uint,  \
                                  threadgroup Candidate *);
MATVEC("int8", Int8Weights, char4, 1)
MATVEC("int8", Int8Weights, char4, 2)
MATVEC("int8", Int8Weights, char4, 4)
MATVEC("int8", Int8Weights, char4, 8)
MATVEC("bf16", Bf16Weights, bfloat4, 1)
MATVEC("bf16", Bf16Weights, bfloat4, 2)
MATVEC("bf16", Bf16Weights, bfloat4, 4)
MATVEC("bf16", Bf16Weights, bfloat4, 8)

// The same on the GPU's neural accelerators, 8 rows a tile whatever the pass
// has: a tile's rows cost about what one does, and each has the same bits
// wherever it lies. Weights are [output][input], scales as above. A SIMD group
// takes an eighth of the inputs, then finishes one of the 8 rows. Input rows
// are padded to whole tiles. Grid {outputs / 32, ceil(rows / 8)}, 256 threads.
template <typename Code>
kernel void accelerated(device float *input [[buffer(0)]],
                        device Code *codes [[buffer(1)]],
                        device const half *scales [[buffer(2)]],
                        device float *output [[buffer(3)]],
                        constant MatvecParams &params [[buffer(4)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint split [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        threadgroup float *parts [[threadgroup(0)]]) { // [split][factor][row][lane]
  constexpr int M = TS_SPLITS, N = TS_LANES, K = TS_QUANT_GROUP;
  constexpr bool Quantized = is_same_v<Code, int8_t>;
  constexpr auto descriptor =
      matmul2d_descriptor(M, N, K, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<descriptor, execution_simdgroup> operation;
  const uint inputs = params.inputs, groups = inputs / K;
  const uint first = split * groups / TS_SPLITS, last = (split + 1) * groups / TS_SPLITS;
  device float *rows = input + ulong(group.y) * M * inputs;
  auto a = tensor(rows, dextents<int, 2>{int(inputs), M}, array<int, 2>{1, int(inputs)});
  const uint factors = kKind == MatvecSwiglu ? 2 : 1;
  for (uint f = 0; f < factors; ++f) {
    const uint block = group.x + f * params.outputs / N;
    auto b = tensor(codes + ulong(block) * N * inputs, dextents<int, 2>{int(inputs), N},
                    array<int, 2>{1, int(inputs)});
    auto a0 = a.template slice<K, M>(0, 0);
    auto b0 = b.template slice<K, N>(0, 0);
    auto part =
        operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    auto sums =
        operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
    for (ushort i = 0; i < sums.get_capacity(); ++i) sums[i] = 0.0f;
    for (uint g = first; g < last; ++g) {
      auto a_slice = a.template slice<K, M>(g * K, 0);
      auto b_slice = b.template slice<K, N>(g * K, 0);
      operation.run(a_slice, b_slice, part);
#pragma unroll
      for (ushort i = 0; i < part.get_capacity(); ++i) {
        if (!part.is_valid_element(i)) continue;
        const uint column = part.get_multidimensional_index(i)[0];
        sums[i] +=
            Quantized ? part[i] * float(scales[(ulong(block) * groups + g) * N + column]) : part[i];
      }
    }
#pragma unroll
    for (ushort i = 0; i < sums.get_capacity(); ++i) {
      if (!sums.is_valid_element(i)) continue;
      auto at = sums.get_multidimensional_index(i);
      parts[((split * factors + f) * M + at[1]) * N + at[0]] = sums[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint row = group.y * M + split;
  if (row >= params.rows) return;
  float totals[2] = {0.0f, 0.0f};
  for (uint f = 0; f < factors; ++f)
#pragma unroll
    for (uint i = 0; i < TS_SPLITS; ++i)
      totals[f] += parts[((i * factors + f) * M + split) * N + lane];
  const uint quads = inputs / 4, column = group.x * N + lane;
  const float inverse =
      kNormalize ? inverse_rms(reinterpret_cast<device const float4 *>(rows) + split * quads, quads,
                               params, lane)
                 : 1.0f;
  float value = totals[0] * inverse;
  if (kKind == MatvecArgmax) {
    const float top = simd_max(value);
    const uint token = simd_min(value == top ? column : ~0u);
    if (lane == 0)
      reinterpret_cast<device Candidate *>(output)[row * (params.outputs / N) + group.x] = {top,
                                                                                            token};
    return;
  }
  if (kKind == MatvecSwiglu) value = totals[1] * inverse * (value / (1.0f + exp(-value)));
  device float *out = output + ulong(row) * params.outputs + column;
  if (kKind == MatvecResidual) value += *out;
  *out = value;
}
template [[host_name("accelerated_int8")]] kernel void accelerated<int8_t>(device float *,
                                                                           device int8_t *,
                                                                           device const half *,
                                                                           device float *,
                                                                           constant MatvecParams &,
                                                                           uint2,
                                                                           uint,
                                                                           uint,
                                                                           threadgroup float *);
template [[host_name("accelerated_bf16")]] kernel void accelerated<bfloat>(device float *,
                                                                           device bfloat *,
                                                                           device const half *,
                                                                           device float *,
                                                                           constant MatvecParams &,
                                                                           uint2,
                                                                           uint,
                                                                           uint,
                                                                           threadgroup float *);

// ---------------------------------------------------------------------------
// Grid {width / 4, rows}.
kernel void embed(device const bfloat4 *table [[buffer(0)]],
                  device const uint *tokens [[buffer(1)]],
                  device float4 *output [[buffer(2)]],
                  constant uint &quads [[buffer(3)]],
                  uint2 at [[thread_position_in_grid]]) {
  output[ulong(at.y) * quads + at.x] = float4(table[ulong(tokens[at.y]) * quads + at.x]);
}

// ---------------------------------------------------------------------------
// Self-attention's queries (if any), keys and values [q heads | k heads | v heads] of
// 128: normalise and rotate queries in place, normalise and rotate keys into
// the cache, copy values to the cache. Grid {heads + 2 kv_heads, rows}, a SIMD
// group each. A lane owns the pairs (i, i + 64), i = lane and lane + 32.
inline float2 rotate_pair(float2 value, float2 angle) {
  return float2(value.x * angle.x - value.y * angle.y, value.y * angle.x + value.x * angle.y);
}

kernel void self_prepare(device float *qkv [[buffer(0)]],
                         device const bfloat *norms [[buffer(1)]], // query's, then key's
                         device const float2 *rope [[buffer(2)]],  // [position][64]
                         device float *keys [[buffer(3)]],
                         device float *values [[buffer(4)]],
                         device const DecoderRow *rows [[buffer(5)]],
                         constant DecoderAttentionParams &params [[buffer(6)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const uint dim = params.head_dim, half_dim = dim / 2;
  const uint width = (params.heads + 2 * params.kv_heads) * dim;
  const DecoderRow row = rows[group.y];
  device float *in = qkv + ulong(group.y) * width + group.x * dim;
  const bool query = group.x < params.heads;
  const uint kv = group.x - params.heads;
  const ulong cache = ulong(row.stream) * params.stream_stride + params.layer_offset;
  if (!query && kv >= params.kv_heads) {
    device float *out =
        values + cache + (ulong(kv - params.kv_heads) * params.capacity + row.position) * dim;
    for (uint i = lane; i < dim; i += 32) out[i] = in[i];
    return;
  }
  device float *out =
      query ? in : keys + cache + (ulong(kv) * params.capacity + row.position) * dim;
  device const bfloat *weight = norms + (query ? 0 : dim);
  device const float2 *angles = rope + ulong(row.position) * half_dim;
  const float2 first(in[lane], in[lane + half_dim]);
  const float2 second(in[lane + 32], in[lane + 32 + half_dim]);
  const float inverse =
      rsqrt(simd_sum(dot(first, first) + dot(second, second)) / float(dim) + params.eps);
  const float2 a = rotate_pair(
      first * inverse * float2(float(weight[lane]), float(weight[lane + half_dim])), angles[lane]);
  const float2 b = rotate_pair(
      second * inverse * float2(float(weight[lane + 32]), float(weight[lane + 32 + half_dim])),
      angles[lane + 32]);
  out[lane] = a.x;
  out[lane + half_dim] = a.y;
  out[lane + 32] = b.x;
  out[lane + 32 + half_dim] = b.y;
}

// Attention of one query head over a cache for up to M rows of a stream, which
// share the reading of keys and values: a threadgroup of TS_SPLITS SIMD groups,
// a lane four components of a head, a SIMD group every eighth key. The parts
// add in SIMD group order, so a row has the same bits at any M. Grid
// {heads, rows / run * ceil(run / M)}.
template <ushort M> struct AttentionParts {
  float scores[TS_CACHE_POSITIONS][M];
  float top[TS_SPLITS][M];
  float sum[TS_SPLITS][M];
  float4 mixed[TS_SPLITS][M][32];
};

template <ushort M, typename Key, typename Value>
inline void attend(thread const float4 (&query)[M],
                   thread const uint (&counts)[M],
                   ushort live,
                   device const Key *keys,
                   device const Value *values,
                   float scale,
                   device float4 *output,
                   uint row_stride,
                   uint split,
                   uint lane,
                   threadgroup AttentionParts<M> &parts) {
  const uint count = counts[live - 1]; // the most: positions ascend
  float top[M], sum[M];                // the same in every lane
#pragma unroll
  for (ushort r = 0; r < M; ++r) top[r] = -INFINITY;
  // Four keys at a time, so that their loads overlap; a cache holds a multiple
  // of 32 keys, so all of them can be read.
  constexpr uint Step = 4 * TS_SPLITS;
  const uint4 offsets = uint4(0, 1, 2, 3) * TS_SPLITS;
  for (uint key = split; key < count; key += Step) {
    float4 k[4];
#pragma unroll
    for (uint i = 0; i < 4; ++i) k[i] = float4(keys[(key + offsets[i]) * 32 + lane]);
#pragma unroll
    for (ushort r = 0; r < M; ++r) {
      const float4 sums = simd_sum(float4(dot(query[r], k[0]), dot(query[r], k[1]),
                                          dot(query[r], k[2]), dot(query[r], k[3]))) *
                          scale;
      const float4 scores = select(float4(-INFINITY), sums, key + offsets < counts[r]);
      top[r] = max(top[r], max(max(scores.x, scores.y), max(scores.z, scores.w)));
      if (lane == 0)
#pragma unroll
        for (uint i = 0; i < 4; ++i) parts.scores[key + offsets[i]][r] = scores[i];
    }
  }
#pragma unroll
  for (ushort r = 0; r < M; ++r)
    if (lane == 0) parts.top[split][r] = top[r];
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (ushort r = 0; r < M; ++r) {
#pragma unroll
    for (uint i = 0; i < TS_SPLITS; ++i) top[r] = max(top[r], parts.top[i][r]);
    sum[r] = 0.0f;
  }
  float4 mixed[M];
#pragma unroll
  for (ushort r = 0; r < M; ++r) mixed[r] = 0.0f;
  for (uint key = split; key < count; key += Step) {
    float4 v[4];
#pragma unroll
    for (uint i = 0; i < 4; ++i) v[i] = float4(values[(key + offsets[i]) * 32 + lane]);
#pragma unroll
    for (ushort r = 0; r < M; ++r) {
      float4 scores;
#pragma unroll
      for (uint i = 0; i < 4; ++i) scores[i] = parts.scores[key + offsets[i]][r];
      const float4 weights = exp(scores - top[r]);
#pragma unroll
      for (uint i = 0; i < 4; ++i) {
        sum[r] += weights[i];
        mixed[r] += weights[i] * v[i];
      }
    }
  }
#pragma unroll
  for (ushort r = 0; r < M; ++r) {
    parts.mixed[split][r][lane] = mixed[r];
    if (lane == 0) parts.sum[split][r] = sum[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (split >= live) return; // a SIMD group finishes a row
  float total = 0.0f;
  float4 value = 0.0f;
#pragma unroll
  for (uint i = 0; i < TS_SPLITS; ++i) {
    total += parts.sum[i][split];
    value += parts.mixed[i][split][lane];
  }
  output[split * row_stride + lane] = value / total;
}

// The rows of a threadgroup: the first, and how many.
template <ushort M>
inline uint2 attention_rows(uint group, constant DecoderAttentionParams &params) {
  const uint groups = (params.run + M - 1) / M;
  const uint offset = group % groups * M;
  return uint2(group / groups * params.run + offset, min(uint(M), params.run - offset));
}

template <ushort M>
kernel void self_attention(device const float4 *qkv [[buffer(0)]],
                           device const float4 *keys [[buffer(1)]],
                           device const float4 *values [[buffer(2)]],
                           device float4 *output [[buffer(3)]],
                           device const DecoderRow *rows [[buffer(4)]],
                           constant DecoderAttentionParams &params [[buffer(5)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint split [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup AttentionParts<M> parts;
  const uint width = (params.heads + 2 * params.kv_heads) * 32;
  const uint2 at = attention_rows<M>(group.y, params);
  const uint end = (at.x / params.run + 1) * params.run - 1; // the run's last row
  float4 query[M];
  uint counts[M];
#pragma unroll
  for (ushort r = 0; r < M; ++r) {
    const uint row = at.x + min(uint(r), at.y - 1);
    query[r] = qkv[ulong(row) * width + group.x * 32 + lane];
    counts[r] = rows[params.whole_run ? end : row].position + 1;
  }
  const uint kv = group.x * params.kv_heads / params.heads;
  const ulong cache = (ulong(rows[at.x].stream) * params.stream_stride + params.layer_offset) / 4 +
                      ulong(kv) * params.capacity * 32;
  attend<M>(query, counts, at.y, keys + cache, values + cache, rsqrt(float(params.head_dim)),
            output + (ulong(at.x) * params.heads + group.x) * 32, params.heads * 32, split, lane,
            parts);
}

// The query is normalised here; the keys were when they were stored.
template <ushort M>
kernel void cross_attention(device const float4 *queries [[buffer(0)]],
                            device const half4 *keys [[buffer(1)]],
                            device const bfloat4 *values [[buffer(2)]],
                            device float4 *output [[buffer(3)]],
                            device const DecoderRow *rows [[buffer(4)]],
                            constant DecoderAttentionParams &params [[buffer(5)]],
                            device const bfloat4 *norm [[buffer(6)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint split [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup AttentionParts<M> parts;
  const uint2 at = attention_rows<M>(group.y, params);
  float4 query[M];
  uint counts[M];
#pragma unroll
  for (ushort r = 0; r < M; ++r) {
    const uint row = at.x + min(uint(r), at.y - 1);
    const float4 raw = queries[(ulong(row) * params.heads + group.x) * 32 + lane];
    query[r] = raw * rsqrt(simd_sum(dot(raw, raw)) / float(params.head_dim) + params.eps) *
               float4(norm[lane]);
    counts[r] = rows[row].encoder_rows;
  }
  const ulong cache = (ulong(rows[at.x].stream) * params.stream_stride + params.layer_offset) / 4 +
                      ulong(group.x) * params.capacity * 32;
  attend<M>(query, counts, at.y, keys + cache, values + cache, rsqrt(float(params.head_dim)),
            output + (ulong(at.x) * params.heads + group.x) * 32, params.heads * 32, split, lane,
            parts);
}

#define ATTENTION(m)                                                                               \
  template [[host_name("self_attention_" #m)]] kernel void self_attention<m>(                      \
      device const float4 *, device const float4 *, device const float4 *, device float4 *,        \
      device const DecoderRow *, constant DecoderAttentionParams &, uint2, uint, uint);            \
  template [[host_name("cross_attention_" #m)]] kernel void cross_attention<m>(                    \
      device const float4 *, device const half4 *, device const bfloat4 *, device float4 *,        \
      device const DecoderRow *, constant DecoderAttentionParams &, device const bfloat4 *, uint2, \
      uint, uint);
ATTENTION(1)
ATTENTION(4)

// ---------------------------------------------------------------------------
// The end of a pass over the target: checks each slot's proposals against the
// target's own tokens, keeps the longest agreeing run and one token more, and
// sets up the next pass's rows. Without proposals this is a greedy step. Once
// every stream has ended, the indirect dispatches already encoded in both
// command buffers in flight are emptied. One SIMD group.
inline uint best_token(device const Candidate *candidates, uint count, uint lane) {
  Candidate mine{-INFINITY, ~0u};
  for (uint i = lane; i < count; i += 32)
    if (candidates[i].value > mine.value) mine = candidates[i];
  return simd_min(mine.value == simd_max(mine.value) ? mine.token : ~0u);
}

kernel void commit(device const Candidate *candidates [[buffer(0)]],
                   device DecoderRow *rows [[buffer(1)]], // [slot][1 + proposals]
                   device uint *tokens [[buffer(2)]],     // [slot][1 + proposals]
                   device uint *outputs [[buffer(3)]],    // [stream][position]
                   device uint *ended [[buffer(4)]],      // [stream]
                   device packed_uint3 *dispatches [[buffer(5)]],
                   constant CommitParams &params [[buffer(6)]],
                   device StreamCounts *counts [[buffer(7)]], // [stream]
                   uint lane [[thread_index_in_simdgroup]]) {
  const uint width = 1 + params.proposals;
  uint live = 0;
  for (uint slot = 0; slot < params.slots; ++slot) {
    device DecoderRow *row = rows + slot * width;
    device uint *token = tokens + slot * width;
    const uint stream = row[0].stream;
    if (simd_max(ended[stream])) continue;
    const uint start = simd_max(row[0].position);
    uint accepted = 0;
    // Every lane takes the same path; lane 0 writes.
    for (uint i = 0;; ++i) {
      const uint at = slot * (1 + params.checked) + i, position = start + 1 + i;
      const uint best = best_token(candidates + at * params.groups, params.groups, lane);
      if (lane == 0) outputs[stream * params.output_stride + position] = best;
      const bool agrees = i < params.checked && simd_max(token[1 + i]) == best;
      if (agrees) ++accepted;
      if (best == params.eos || position + 1 >= params.limit) {
        simdgroup_barrier(mem_flags::mem_device);
        if (lane == 0) ended[stream] = position;
        break;
      }
      if (!agrees) {
        simdgroup_barrier(mem_flags::mem_device);
        if (lane == 0) token[0] = best;
        for (uint k = lane; k < width; k += 32) row[k].position = position + k;
        ++live;
        break;
      }
    }
    if (lane == 0) {
      counts[stream].passes += 1;
      counts[stream].proposed += params.checked;
      counts[stream].accepted += accepted;
    }
  }
  if (live == 0)
    for (uint i = lane; i < params.dispatches; i += 32) dispatches[i] = packed_uint3(0, 0, 0);
}

// ---------------------------------------------------------------------------
// A final norm: the rows an output projection reads. Grid {rows}.
kernel void final_norm(device const float4 *input [[buffer(0)]],
                       device const bfloat4 *weight [[buffer(1)]],
                       device float4 *output [[buffer(2)]],
                       constant NormParams &params [[buffer(3)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  const uint quads = params.width / 4;
  device const float4 *in = input + ulong(row) * quads;
  float squares = 0.0f;
  for (uint i = lane; i < quads; i += 32) squares += dot(in[i], in[i]);
  const float inverse = rsqrt(simd_sum(squares) / float(params.width) + params.eps);
  for (uint i = lane; i < quads; i += 32)
    output[ulong(row) * quads + i] = in[i] * inverse * float4(weight[i]);
}

// ---------------------------------------------------------------------------
// The draft (cohere-transcribe-2.0-dflash, docs/draft-format.md): DFlash 2 and
// cross-attention. A slot's block is its last token's row and one row for each
// proposal. The draft's layers run on the decoder kernels above, with keys and
// values of their own: those of the tokens so far come from the target's
// layers' outputs, and the block's lie in the rows after them.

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
