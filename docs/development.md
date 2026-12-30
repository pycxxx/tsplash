# Development

## Build

Needs macOS 26.4 or later and Xcode's command line tools. The kernels are embedded as source and compiled by macOS on
first use, so no Metal toolchain is needed. The programs start on macOS 14 or later, but say there that they need 26.4.

```sh
make                    # build/tsplash
make install            # to PREFIX/bin, /usr/local by default
make dist               # the package for a release
```

## In other programs

[include/tsplash.h](../include/tsplash.h) is a C interface that takes audio from memory. The crate `tsplash-sys`, whose
manifest is `Cargo.toml`, builds the sources and offers the same to Rust. A program with it can run on macOS 14, where
`tsplash_supported` returns false.

```sh
cargo test                                             # no model needed
TSPLASH_MODEL=DIR TSPLASH_DRAFT=DIR cargo test         # also transcribes
```

A release raises the version in both `Makefile` and `Cargo.toml`.

## Word timestamps

The checkpoints hold two small heads that read the encoder's hidden states, and tsplash aligns with them as Transformers'
`align_word_timestamps` does, a chunk at a time: the first places the transcript's words on 80 ms rows, the second moves
their starts and ends to 10 ms. They run on the CPU while the GPU decodes, so they add about 1 ms a recording. The text
is the same with and without them.

On the 28 clips in `tests/samples.json`, in both styles, at least 98% of the starts and ends are the reference's to the
hundredth of a second. Unlike Transformers, tsplash also times characters outside the tokenizer's vocabulary, such as
棄, which moves the words beside them. The last word before music or a long silence can end late.

## Weights

The weights are quantised to int8 at load, the encoder's with a scale per output and
the decoder's with one per 64 inputs. `--weights bf16` keeps them as they are, and
needs almost twice the memory. Convolutions, embeddings, norms and the
cross-attention's inputs stay in BF16 either way.

GPUs without neural accelerators (before M5) take other kernels, which the unit tests cover, but no such Mac has been
tried.

## Tests

```sh
make test                                 # no model needed
make model-test MODEL=DIR [DRAFT=DIR]     # minutes
```

The first covers features, splitting, joining, the tokenizer, file parsing and
every projection kernel against the CPU. The second covers transcripts against
Transformers, short and long, equal tokens at every batch size and with a draft,
and the draft's context and pass against its `parity.safetensors`.
`tests/make_reference.py` regenerates `tests/data`.

Two environment variables help with testing: `TSPLASH_NO_ACCELERATORS=1` takes the kernels of GPUs before M5, and
`TSPLASH_FREE_MEMORY=BYTES` replaces the measured free memory, of which a batch takes at most half.

Before a commit, `make format` formats the sources by `.clang-format`, and `make lint` checks them. Files copied from
Splash keep its format.

## Layout

| Path | Contents |
| --- | --- |
| `include/tsplash.h`, `src/c_api.mm` | The C interface for other programs, and `rust/` the crate |
| `src/asr_model.hpp` | The interface a model implements; `asr_model.mm` picks one by `model_type` |
| `src/cohere/` | Cohere Transcribe 2: configuration, features, encoder, tokenizer, word times |
| `src/nn/` | What other models can share: projections, the Transformer decoder, the draft |
| `src/core/` | Metal, and safetensors, JSON and audio files |
| `kernels/` | Metal kernels, `decoder.metal` and `draft.metal` for `src/nn/`; `kernels/splash/` holds those copied from Splash |

## Sources and licence

Apache-2.0, in [LICENSE](../LICENSE). From Splash (Apache-2.0), commit
`9b9c018a3c98277a1c245917b24a96858ec18f5a`: the files in `kernels/splash/`, each
with a note of its changes, and the design of the dense tile in
`kernels/encoder.metal` and of the split projections in `kernels/decoder.metal`.
Splash's pull request 1306 (`cc89cc871a4010f548f73f2c2a88ddf8e2c04813`) served as a
reference for tensor names and layouts; none of its code is included.
