#pragma once
// Structures shared by the Metal kernels and the host. Every field is 4 bytes.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cstdint>
#endif

// Rows a dense encoder tile computes at once; row buffers are padded to it.
#define TS_TILE_ROWS 64u
#define TS_TILE_COLUMNS 64u
// Inputs it takes at a time.
#define TS_DENSE_CHUNK 128u
// Output columns a decoder block interleaves: one per SIMD lane.
#define TS_LANES 32u
#define TS_BLOCKS_PER_GROUP 4u
// SIMD groups that share a decoder block's inputs.
#define TS_SPLITS 8u
// Rows a head's cache holds at most: 512 positions, and the proposals past them.
#define TS_CACHE_POSITIONS 544u
// Inputs that share one int8 scale.
#define TS_QUANT_GROUP 64u

struct NormParams {
  uint32_t rows;
  uint32_t width;
  float eps;
};

struct CopyParams {
  uint32_t quads; // a row
};

struct LinearParams {
  uint32_t rows;
  uint32_t inputs;
  uint32_t outputs;
  float scale; // of the residual update
};

struct ConvParams {
  uint32_t in_rows, in_columns;
  uint32_t out_rows, out_columns;
  uint32_t channels;
};

struct DepthwiseParams {
  uint32_t rows;
  uint32_t width;
  uint32_t kernel_size;
};

struct HeadNormParams {
  uint32_t rows;
  uint32_t heads;
  uint32_t head_dim;
  uint32_t row_stride;
  float eps;
};

struct CrossStoreParams {
  uint32_t rows;
  uint32_t heads;
  uint32_t head_dim;
  uint32_t capacity; // rows a head's cache holds
  float eps;
};

// One decoder row: a token of one stream at one position.
struct DecoderRow {
  uint32_t stream;
  uint32_t position;
  uint32_t encoder_rows;
  uint32_t reserved;
};

struct MatvecParams {
  uint32_t rows;
  uint32_t inputs;
  uint32_t outputs;
  float eps;
};

// A token and its logit.
struct Candidate {
  float value;
  uint32_t token;
};

// Attention takes up to this many rows of a stream at once.
#define TS_ATTENTION_ROWS 4u

struct DecoderAttentionParams {
  uint32_t rows;
  uint32_t heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t capacity;      // positions (self) or encoder rows (cross) a head's cache holds
  uint32_t stream_stride; // elements between the caches of two streams
  uint32_t layer_offset;  // elements to this layer's cache within a stream's
  uint32_t run;           // consecutive rows of one stream, at consecutive positions
  uint32_t whole_run;     // a row sees all rows of its run, not only those before it
  float eps;
};

// A decoder slot is a stream still being decoded; it has 1 + proposals rows.
struct CommitParams {
  uint32_t slots;
  uint32_t groups;    // argmax candidates per row
  uint32_t proposals; // drafted tokens per slot; 0 for plain greedy decoding
  uint32_t checked;   // of those, how many this pass verified: 0 after the prompt
  uint32_t eos;
  uint32_t limit; // positions a stream may fill
  uint32_t output_stride;
  uint32_t dispatches; // indirect dispatches to stop once every stream has ended
};

// Channels that share a coefficient of the draft's convolution.
#define TS_CONV_GROUP 16u

// The draft's convolution around a sublayer, over rows that are a slot's block.
struct DraftConvParams {
  uint32_t rows;
  uint32_t run; // rows of a block; its first has none before it
  uint32_t width;
  uint32_t stage; // 0 before the sublayer, 1 after it
  float eps;
};

struct DraftParams {
  uint32_t slots;
  uint32_t proposals; // a slot's block has one row more, the last token's
  uint32_t width;
  uint32_t vocabulary;
  uint32_t candidates; // the selector's, per proposal: at most 16
  uint32_t rank;       // the selector's
  float eps;
};

// What a stream's speculative decoding did.
struct StreamCounts {
  uint32_t passes;
  uint32_t proposed;
  uint32_t accepted;
};
