// Conformer encoder kernels: dense bf16 projections on matmul2d with their
// activation or residual update fused in, RMS norms, and convolutions.
//
// The residual stream is fp32; everything read by a projection is bf16.
// The dense tile follows Splash's dense_linear.metal (Apache-2.0, commit
// 9b9c018a3c98277a1c245917b24a96858ec18f5a).

#include "params.h"
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant bool kBias [[function_constant(0)]];

inline float silu(float x) { return x / (1.0f + exp(-x)); }

// ---------------------------------------------------------------------------
// RMSNorm of fp32 rows to bf16: one threadgroup of 32 threads a row.
kernel void rms_norm(device const float4 *x [[buffer(0)]],
                     device const bfloat4 *weight [[buffer(1)]],
                     device bfloat4 *output [[buffer(2)]],
                     constant NormParams &params [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const uint quads = params.width / 4;
  device const float4 *in = x + ulong(row) * quads;
  float sum = 0.0f;
  for (uint i = lane; i < quads; i += 32) sum += dot(in[i], in[i]);
  const float inverse = rsqrt(simd_sum(sum) / float(params.width) + params.eps);
  device bfloat4 *out = output + ulong(row) * quads;
  for (uint i = lane; i < quads; i += 32) out[i] = bfloat4(in[i] * inverse * float4(weight[i]));
}

// Keeps the residual stream for the timestamp heads. Grid {width / 4, rows}.
kernel void copy_rows(device const float4 *input [[buffer(0)]],
                      device float4 *output [[buffer(1)]],
                      constant CopyParams &params [[buffer(2)]],
                      uint2 at [[thread_position_in_grid]]) {
  const ulong i = ulong(at.y) * params.quads + at.x;
  output[i] = input[i];
}

// ---------------------------------------------------------------------------
// Dense projections. output[r][n] = f(sum_k input[r][k] weight[n][k] + bias[n]).
// Grid {outputs / 64, ceil(rows / 64)} of 128 threads. Int8 weights have a scale
// an output.

#define DENSE_SETUP                                                                                \
  constexpr bool Quantized = is_same_v<Weight, int8_t>;                                            \
  const uint row_origin = group.y * TS_TILE_ROWS;                                                  \
  const uint column_origin = group.x * TS_TILE_COLUMNS;                                            \
  const uint inputs = params.inputs;                                                               \
  auto a = tensor(input + ulong(row_origin) * inputs, dextents<int, 2>{int(inputs), TS_TILE_ROWS}, \
                  array<int, 2>{1, int(inputs)});                                                  \
  constexpr auto descriptor =                                                                      \
      matmul2d_descriptor(TS_TILE_ROWS, TS_TILE_COLUMNS, TS_DENSE_CHUNK, false, true, false,       \
                          matmul2d_descriptor::mode::multiply_accumulate);                         \
  matmul2d<descriptor, execution_simdgroups<4>> operation;                                         \
  auto a0 = a.template slice<TS_DENSE_CHUNK, TS_TILE_ROWS>(0, 0);                                  \
  auto w0 = tensor(weights, dextents<int, 2>{int(inputs), TS_TILE_COLUMNS},                        \
                   array<int, 2>{1, int(inputs)});                                                 \
  auto b0 = w0.template slice<TS_DENSE_CHUNK, TS_TILE_COLUMNS>(0, 0);

// name[i] = the weighted sums of a tile of outputs from `origin` on.
#define DENSE_SUMS(name, origin)                                                                   \
  auto name =                                                                                      \
      operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();  \
  _Pragma("unroll") for (ushort i = 0; i < name.get_capacity(); ++i) name[i] = 0.0f;               \
  {                                                                                                \
    auto b =                                                                                       \
        tensor(weights + ulong(origin) * inputs, dextents<int, 2>{int(inputs), TS_TILE_COLUMNS},   \
               array<int, 2>{1, int(inputs)});                                                     \
    for (uint chunk = 0; chunk < inputs / TS_DENSE_CHUNK; ++chunk) {                               \
      auto a_slice = a.template slice<TS_DENSE_CHUNK, TS_TILE_ROWS>(chunk * TS_DENSE_CHUNK, 0);    \
      auto b_slice = b.template slice<TS_DENSE_CHUNK, TS_TILE_COLUMNS>(chunk * TS_DENSE_CHUNK, 0); \
      operation.run(a_slice, b_slice, name);                                                       \
      threadgroup_barrier(mem_flags::mem_none);                                                    \
    }                                                                                              \
  }

enum DenseKind { DensePlain, DenseSilu, DenseResidual };

template <DenseKind Kind, typename Output, typename Weight>
kernel void dense(device bfloat *input [[buffer(0)]],
                  device Weight *weights [[buffer(1)]],
                  device const bfloat *bias [[buffer(2), function_constant(kBias)]],
                  device Output *output [[buffer(3)]],
                  device const float *scales [[buffer(4)]],
                  constant LinearParams &params [[buffer(5)]],
                  uint2 group [[threadgroup_position_in_grid]]) {
  DENSE_SETUP
  DENSE_SUMS(sums, column_origin)
#pragma unroll
  for (ushort i = 0; i < sums.get_capacity(); ++i) {
    if (!sums.is_valid_element(i)) continue;
    auto index = sums.get_multidimensional_index(i);
    const uint row = row_origin + index[1];
    if (row >= params.rows) continue;
    const uint column = column_origin + index[0];
    float value = sums[i];
    if (Quantized) value *= scales[column];
    if (kBias) value += float(bias[column]);
    device Output *out = output + ulong(row) * params.outputs + column;
    if (Kind == DenseSilu) value = silu(value);
    if (Kind == DenseResidual) value = float(*out) + params.scale * value;
    *out = Output(value);
  }
}

#define DENSE(name, Kind, Output, Weight)                                                          \
  template [[host_name(name)]] kernel void dense<Kind, Output, Weight>(                            \
      device bfloat *, device Weight *, device const bfloat *, device Output *,                    \
      device const float *, constant LinearParams &, uint2);
DENSE("dense_plain", DensePlain, bfloat, bfloat)
DENSE("dense_plain_int8", DensePlain, bfloat, int8_t)
DENSE("dense_plain_f32", DensePlain, float, bfloat)
DENSE("dense_silu", DenseSilu, bfloat, bfloat)
DENSE("dense_residual", DenseResidual, float, bfloat)
DENSE("dense_residual_int8", DenseResidual, float, int8_t)

// Two projections of the same rows multiplied element by element. The weights,
// scales and biases of the second follow all of the first's. SwiGLU: silu(first) *
// second. GLU: first * sigmoid(second).
template <bool Swish, typename Weight>
kernel void dense_gated(device bfloat *input [[buffer(0)]],
                        device Weight *weights [[buffer(1)]],
                        device const bfloat *bias [[buffer(2)]],
                        device bfloat *output [[buffer(3)]],
                        device const float *scales [[buffer(4)]],
                        constant LinearParams &params [[buffer(5)]],
                        uint2 group [[threadgroup_position_in_grid]]) {
  DENSE_SETUP
  DENSE_SUMS(first, column_origin)
  DENSE_SUMS(second, params.outputs + column_origin)
#pragma unroll
  for (ushort i = 0; i < first.get_capacity(); ++i) {
    if (!first.is_valid_element(i)) continue;
    auto index = first.get_multidimensional_index(i);
    const uint row = row_origin + index[1];
    if (row >= params.rows) continue;
    const uint column = column_origin + index[0];
    float x = first[i], y = second[i];
    if (Quantized) {
      x *= scales[column];
      y *= scales[params.outputs + column];
    }
    x += float(bias[column]);
    y += float(bias[params.outputs + column]);
    output[ulong(row) * params.outputs + column] =
        bfloat(Swish ? silu(x) * y : x / (1.0f + exp(-y)));
  }
}

#define DENSE_GATED(name, Swish, Weight)                                                           \
  template [[host_name(name)]] kernel void dense_gated<Swish, Weight>(                             \
      device bfloat *, device Weight *, device const bfloat *, device bfloat *,                    \
      device const float *, constant LinearParams &, uint2);
DENSE_GATED("dense_swiglu", true, bfloat)
DENSE_GATED("dense_swiglu_int8", true, int8_t)
DENSE_GATED("dense_glu", false, bfloat)
DENSE_GATED("dense_glu_int8", false, int8_t)

// ---------------------------------------------------------------------------
// Subsampler convolutions, 3 x 3 with stride 2 and padding 1, rows x columns x
// channels. Grid {out_columns, out_rows}, a thread per 4 channels.

// The first: one input channel; weights [channels][3][3].
kernel void conv_first(device const float *input [[buffer(0)]],
                       device const bfloat *weights [[buffer(1)]],
                       device const bfloat *bias [[buffer(2)]],
                       device bfloat *output [[buffer(3)]],
                       constant ConvParams &params [[buffer(4)]],
                       uint3 at [[thread_position_in_grid]]) {
  const uint c = at.x;
  float sum = float(bias[c]);
  for (int i = 0; i < 3; ++i) {
    const int row = int(at.z) * 2 + i - 1;
    if (row < 0 || row >= int(params.in_rows)) continue;
    for (int j = 0; j < 3; ++j) {
      const int column = int(at.y) * 2 + j - 1;
      if (column < 0 || column >= int(params.in_columns)) continue;
      sum +=
          (input[uint(row) * params.in_columns + uint(column)]) * float(weights[c * 9 + i * 3 + j]);
    }
  }
  output[(ulong(at.z) * params.out_columns + at.y) * params.channels + c] = bfloat(silu(sum));
}

// Depthwise; no activation.
kernel void conv_depthwise2d(device const bfloat *input [[buffer(0)]],
                             device const bfloat *weights [[buffer(1)]],
                             device const bfloat *bias [[buffer(2)]],
                             device bfloat *output [[buffer(3)]],
                             constant ConvParams &params [[buffer(4)]],
                             uint3 at [[thread_position_in_grid]]) {
  const uint c = at.x;
  float sum = float(bias[c]);
  for (int i = 0; i < 3; ++i) {
    const int row = int(at.z) * 2 + i - 1;
    if (row < 0 || row >= int(params.in_rows)) continue;
    for (int j = 0; j < 3; ++j) {
      const int column = int(at.y) * 2 + j - 1;
      if (column < 0 || column >= int(params.in_columns)) continue;
      sum += float(input[(ulong(row) * params.in_columns + uint(column)) * params.channels + c]) *
             float(weights[c * 9 + i * 3 + j]);
    }
  }
  output[(ulong(at.z) * params.out_columns + at.y) * params.channels + c] = bfloat(sum);
}

// ---------------------------------------------------------------------------
// The conformer's depthwise convolution over time with its batch norm folded
// into alpha and beta, then SiLU. Weights [kernel][width]. Grid {width / 4, rows}.
kernel void depthwise_silu(device const bfloat4 *input [[buffer(0)]],
                           device const bfloat4 *weights [[buffer(1)]],
                           device const float4 *alpha [[buffer(2)]],
                           device const float4 *beta [[buffer(3)]],
                           device bfloat4 *output [[buffer(4)]],
                           constant DepthwiseParams &params [[buffer(5)]],
                           uint2 at [[thread_position_in_grid]]) {
  const uint quads = params.width / 4;
  const int half_kernel = int(params.kernel_size / 2);
  float4 sum = 0.0f;
  for (int i = 0; i < int(params.kernel_size); ++i) {
    const int row = int(at.y) + i - half_kernel;
    if (row < 0 || row >= int(params.rows)) continue;
    sum += float4(input[uint(row) * quads + at.x]) * float4(weights[uint(i) * quads + at.x]);
  }
  const float4 value = sum * alpha[at.x] + beta[at.x];
  output[ulong(at.y) * quads + at.x] = bfloat4(value / (1.0f + exp(-value)));
}

// ---------------------------------------------------------------------------
// RMSNorm of each query and key head, then RoPE, in place. A row holds the
// query heads, then the key heads. Grid {2 heads, rows}, 32 threads each; a
// thread owns the pairs (i, i + head_dim / 2).
kernel void head_norm_rope(device bfloat *qk [[buffer(0)]],
                           device const bfloat *norms [[buffer(1)]], // query's, then key's
                           device const float2 *rope [[buffer(2)]],  // [row][head_dim / 2]
                           constant HeadNormParams &params [[buffer(3)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint half_dim = params.head_dim / 2;
  device bfloat *values = qk + ulong(group.y) * params.row_stride + group.x * params.head_dim;
  device const bfloat *weight = norms + (group.x / params.heads) * params.head_dim;
  device const float2 *angles = rope + ulong(group.y) * half_dim;
  float sum = 0.0f;
  for (uint i = lane; i < half_dim; i += 32) {
    const float a = float(values[i]), b = float(values[i + half_dim]);
    sum += a * a + b * b;
  }
  const float inverse = rsqrt(simd_sum(sum) / float(params.head_dim) + params.eps);
  for (uint i = lane; i < half_dim; i += 32) {
    const float a = float(values[i]) * inverse * float(weight[i]);
    const float b = float(values[i + half_dim]) * inverse * float(weight[i + half_dim]);
    const float2 angle = angles[i];
    values[i] = bfloat(a * angle.x - b * angle.y);
    values[i + half_dim] = bfloat(b * angle.x + a * angle.y);
  }
}

// The decoder's cross-attention keys (normalised) and values from one
// projection's rows [keys | values], stored by head. Grid {heads, rows}.
kernel void cross_store(device const bfloat4 *input [[buffer(0)]],
                        device const bfloat4 *norm [[buffer(1)]],
                        device half4 *keys [[buffer(2)]],
                        device bfloat4 *values [[buffer(3)]],
                        constant CrossStoreParams &params [[buffer(4)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const uint quads = params.head_dim / 4; // 32: a quad a lane
  device const bfloat4 *k = input + (ulong(group.y) * 2 * params.heads + group.x) * quads;
  device const bfloat4 *v = k + params.heads * quads;
  const float4 value = float4(k[lane]);
  const float inverse = rsqrt(simd_sum(dot(value, value)) / float(params.head_dim) + params.eps);
  const ulong at = (ulong(group.x) * params.capacity + group.y) * quads + lane;
  keys[at] = half4(value * inverse * float4(norm[lane]));
  values[at] = v[lane];
}
