# Development

## Build

Needs macOS 26.4 or later and Xcode's command line tools. The kernels are embedded as source and compiled by macOS on
first use, so no Metal toolchain is needed.

```sh
make                    # build/tsplash
make install            # to PREFIX/bin, /usr/local by default
make dist               # the package for a release
```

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

## Layout

| Path | Contents |
| --- | --- |
| `src/asr_model.hpp` | The interface a model implements; `asr_model.mm` picks one by `model_type` |
| `src/cohere/` | Cohere Transcribe 2: features, encoder, decoder, draft, tokenizer |
| `src/core/` | Metal, safetensors and audio files |
| `kernels/` | Metal kernels; `kernels/splash/` holds those copied from Splash |

## Sources and licence

Apache-2.0, in [LICENSE](../LICENSE). From Splash (Apache-2.0), commit
`9b9c018a3c98277a1c245917b24a96858ec18f5a`: the files in `kernels/splash/`, each
with a note of its changes, and the design of the dense tile in
`kernels/encoder.metal` and of the split projections in `kernels/decoder.metal`.
Splash's pull request 1306 (`cc89cc871a4010f548f73f2c2a88ddf8e2c04813`) served as a
reference for tensor names and layouts; none of its code is included.
