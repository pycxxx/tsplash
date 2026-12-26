# tsplash

A speech recognition engine for Apple silicon, built around the model, in the
style of [Splash](https://github.com/incoai/splash): C++ and Objective-C++ with
hand-written Metal kernels, and no other dependencies.

It runs Cohere Transcribe 2 from the official BF16 safetensors: all 14 languages or
automatic detection, verbatim or clean, audio of any length, several recordings at
once, and speculative decoding. Word timestamps are not implemented.

## Supported models

| Model (`--model`) | Draft (`--draft`, optional) | Draft trained on |
| --- | --- | --- |
| [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B) | [pycxxx/cohere-transcribe-2.0-dflash](https://huggingface.co/pycxxx/cohere-transcribe-2.0-dflash) | 1,621 hours, mostly spontaneous speech |
| [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (Nano) | [pycxxx/cohere-transcribe-2.0-nano-dflash](https://huggingface.co/pycxxx/cohere-transcribe-2.0-nano-dflash) | 195 hours of read speech |

A draft makes decoding faster and does not change the transcript. Each works only with the
model in its row. Both models and both drafts cover the same 14 languages: ar de el en es
fr it ja ko nl pl pt vi zh. No other model is supported: `--model` needs a `config.json` with the
`model_type` `cohere_asr_v2`, and `--draft` one with `cohere_asr_v2_dflash`.

## Compared with transcribe.cpp

One recording at a time, tsplash with a draft is **178 to 190% faster than transcribe.cpp** on the 2B and
**225 to 233% faster** on Nano; without a draft, 68 to 71% and 83 to 88%.

| Model | Recording | Batch | tsplash | tsplash with a draft |
| --- | --- | ---: | ---: | ---: |
| 2B | English, 35.3 s | 1 | 68% (1.7x) | **190% (2.9x)** |
| 2B | Chinese, 31.1 s | 1 | 71% (1.7x) | **178% (2.8x)** |
| 2B | Chinese, 31.1 s | 8 | 193% (2.9x) | **214% (3.1x)** |
| Nano | English, 35.3 s | 1 | 83% (1.8x) | **225% (3.2x)** |
| Nano | Chinese, 31.1 s | 1 | 88% (1.9x) | **233% (3.3x)** |
| Nano | Chinese, 31.1 s | 8 | 353% (4.5x) | **373% (4.7x)** |

Faster means speed: 100% faster is half the time. Total time to transcribe a recording against transcribe.cpp
`fcdf11ce` with Q8_0 weights, on a MacBook Pro with an M5 Pro (20 GPU cores) and 64 GB of memory.
The times are under [Speed](#speed) and [Speculative decoding](#speculative-decoding).

## Build and use

Needs macOS 26.4 or later and Xcode's command line tools. The kernels are
embedded as source and compiled by macOS on first use, so no Metal toolchain is
needed.

```sh
make
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir nano
build/tsplash --model nano --language en recording.wav
build/tsplash --model nano --clean *.wav                  # language detected

hf download pycxxx/cohere-transcribe-2.0-nano-dflash --local-dir nano-draft
build/tsplash --model nano --draft nano-draft --json a.wav # same text, faster; with timing
```

`--help` lists the options. Any audio file macOS can read works. Recordings over
35 s are cut at the quietest point in the last 5 s of each window and the texts
rejoined, as the official processor does.

The weights are quantised to int8 at load, the encoder's with a scale per output and
the decoder's with one per 64 inputs. `--weights bf16` keeps them as they are, and
needs almost twice the memory. Convolutions, embeddings, norms and the
cross-attention's inputs stay in BF16 either way.

Tested only on an M5 Pro with 64 GB of memory. GPUs without neural accelerators
(before M5) take other kernels, which the unit tests cover, but no such Mac has been tried.

## Accuracy

Against the transcripts that the checkpoints ship (`tests/samples.json`:
Transformers in FP32, 28 FLEURS clips in both styles):

| Model | Weights | Identical | Character error rate |
| --- | --- | ---: | ---: |
| 2B | int8 | 54 of 56 | 0.206% |
| 2B | BF16 | 54 of 56 | 0.020% |
| Nano | int8 | 55 of 56 | 0.010% |
| Nano | BF16 | 55 of 56 | 0.010% |

In int8 the 2B differs in one Polish clip, in both styles: it spells out an
abbreviation (*p.n.e.*, BC). The other differences are single characters or words, where
Transformers itself is least decided.

A few clips say little about int8, so also against human transcripts: 533 clips of the
FLEURS test split in 14 languages, 1.7 hours, without case and punctuation. Word
errors leave out Chinese, Japanese and Korean:

| Model | Weights | Word error rate | Character error rate |
| --- | --- | ---: | ---: |
| 2B | int8 | 3.57% | 1.50% |
| 2B | BF16 | 3.54% | 1.50% |
| Nano | int8 | 5.23% | 2.18% |
| Nano | BF16 | 5.23% | 2.19% |

## Speed

MacBook Pro, M5 Pro (20 GPU cores), 64 GB of memory, macOS 27.0.1, 2026-12-26; medians of 9 runs (4 for
batches), the engines taking turns. transcribe.cpp is `fcdf11ce` with Q8_0
weights on Metal. Milliseconds a recording:

| Model | Recording | Batch | Engine | Encoder | Decoder | Total |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| 2B | English, 35.3 s | 1 | tsplash | 100.7 | 122.3 | **228.7** |
| | | | transcribe.cpp | 198.3 | 182.8 | 383.9 |
| 2B | Chinese, 31.1 s | 1 | tsplash | 76.7 | 80.7 | **160.8** |
| | | | transcribe.cpp | 154.2 | 118.0 | 274.2 |
| 2B | Chinese, 31.1 s | 8 | tsplash | 75.6 | 14.9 | **90.9** |
| | | | transcribe.cpp | 145.9 | 117.8 | 266.0 |
| Nano | English, 35.3 s | 1 | tsplash | 25.0 | 68.3 | **98.5** |
| | | | transcribe.cpp | 63.0 | 114.6 | 180.0 |
| Nano | Chinese, 31.1 s | 1 | tsplash | 17.6 | 46.6 | **68.0** |
| | | | transcribe.cpp | 50.6 | 75.5 | 127.7 |
| Nano | Chinese, 31.1 s | 8 | tsplash | 17.7 | 8.5 | **26.6** |
| | | | transcribe.cpp | 44.2 | 74.7 | 120.6 |

tsplash's total is wall-clock time; transcribe.cpp's is the sum of its stages.
The recordings are transcribe.cpp's `samples/dots.wav` and `samples/zh-long.wav`.
Under a sustained load the GPU slows down: the 2B's encoder, then in BF16, once went from
79 to 114 ms within twelve runs back to back.

```sh
bench/compare.py --model DIR --audio en:dots.wav --audio zh:zh-long.wav \
    --gguf FILE --transcribe-cli PATH --batch 1 8
```

## Speculative decoding

`--draft` takes a directory in the format of the
[cohere-transcribe-2.0-dflash](https://github.com/pycxxx/cohere-transcribe-2.0-dflash)
repository (`docs/draft-format.md` there, version 1). A draft for another model or
format version is refused; the target's exact revision is not checked. The tokens
are always those of plain greedy decoding, because a row's arithmetic does not
depend on the rows beside it; `make model-test` checks this.

With the drafts under [Supported models](#supported-models) and 7 proposals (the default), on the
same Mac, 2026-12-26. Milliseconds a recording, medians of 6 runs; for the FLEURS
row, means over the checkpoints' 28 clips (14 languages, test split, language
detected), 2 runs each:

| Model | Recording | Batch | Decoder, plain | Decoder, draft | Total, plain | Total, draft |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2B | English, 35.3 s | 1 | 122.2 | 27.1 | 228.1 | **132.4** |
| 2B | Chinese, 31.1 s | 1 | 80.9 | 19.1 | 160.1 | **98.7** |
| 2B | FLEURS, 28 clips | 1 | 64.6 | 16.2 | 112.8 | **64.4** |
| 2B | English, 35.3 s | 8 | 35.7 | 14.9 | 136.7 | **116.1** |
| 2B | Chinese, 31.1 s | 8 | 15.2 | 8.6 | 91.4 | **84.7** |
| Nano | English, 35.3 s | 1 | 68.7 | 26.4 | 98.3 | **55.4** |
| Nano | Chinese, 31.1 s | 1 | 45.3 | 16.5 | 66.8 | **38.3** |
| Nano | FLEURS, 28 clips | 1 | 35.4 | 13.7 | 48.3 | **26.3** |
| Nano | English, 35.3 s | 8 | 20.1 | 14.2 | 45.8 | **39.9** |
| Nano | Chinese, 31.1 s | 8 | 8.5 | 7.3 | 26.6 | **25.5** |

The transcripts were the same with and without the draft in every run. 7 proposals
were the fastest for Nano, and for the 2B in batches. For the 2B one recording at a
time, `--draft-tokens 15` was faster: 128.3, 97.7 and 63.5 ms in total. In batches of 8, Nano with 15 was slower than without a draft.

## Memory

Same Mac and transcribe.cpp build. "Draft" is with 7 proposals. The 2B's draft rows here
and under GPU power were measured with its previous draft, which has the same size.

| Model | Recording | Batch | Engine | Footprint, GB | Metal, GB |
| --- | --- | ---: | --- | ---: | ---: |
| 2B | English, 35.3 s | 1 | tsplash | 2.63 | 2.36 |
| 2B | English, 35.3 s | 1 | tsplash, draft | 2.67 | 2.41 |
| 2B | English, 35.3 s | 1 | transcribe.cpp | 0.25 | 2.62 |
| 2B | Chinese, 31.1 s | 1 | tsplash | 2.63 | 2.36 |
| 2B | Chinese, 31.1 s | 1 | tsplash, draft | 2.66 | 2.41 |
| 2B | Chinese, 31.1 s | 1 | transcribe.cpp | 0.25 | 2.61 |
| 2B | Chinese, 31.1 s | 8 | tsplash | 2.93 | 2.62 |
| 2B | Chinese, 31.1 s | 8 | tsplash, draft | 2.97 | 2.67 |
| 2B | Chinese, 31.1 s | 8 | transcribe.cpp | 0.28 | 2.61 |
| Nano | English, 35.3 s | 1 | tsplash | 0.89 | 0.64 |
| Nano | English, 35.3 s | 1 | tsplash, draft | 0.93 | 0.68 |
| Nano | English, 35.3 s | 1 | transcribe.cpp | 0.21 | 0.77 |
| Nano | Chinese, 31.1 s | 1 | tsplash | 0.89 | 0.64 |
| Nano | Chinese, 31.1 s | 1 | tsplash, draft | 0.94 | 0.68 |
| Nano | Chinese, 31.1 s | 1 | transcribe.cpp | 0.22 | 0.76 |
| Nano | Chinese, 31.1 s | 8 | tsplash | 1.06 | 0.78 |
| Nano | Chinese, 31.1 s | 8 | tsplash, draft | 1.09 | 0.82 |
| Nano | Chinese, 31.1 s | 8 | transcribe.cpp | 0.27 | 0.76 |

**Footprint** is the process's peak memory as macOS counts it, loading included. It leaves out weights used straight
from a mapped file, as transcribe.cpp does; **Metal**, the peak of all GPU buffers, includes them. The two overlap,
so do not add them.

## GPU power

**These were measured before the encoder moved from BF16 to int8.** **GPU peak** is the highest average power over
500 ms, and **GPU energy** is per recording, without loading. Both are the whole GPU's. GPU utilisation peaked at 96 to
100% in every row.

| Model | Recording | Batch | Engine | GPU peak, W | GPU energy, J |
| --- | --- | ---: | --- | ---: | ---: |
| 2B | English, 35.3 s | 1 | tsplash | 26.6 | 6.13 |
| 2B | English, 35.3 s | 1 | tsplash, draft | 31.9 | 4.56 |
| 2B | English, 35.3 s | 1 | transcribe.cpp | 27.0 | 9.16 |
| 2B | Chinese, 31.1 s | 1 | tsplash | 29.6 | 4.89 |
| 2B | Chinese, 31.1 s | 1 | tsplash, draft | 37.3 | 3.81 |
| 2B | Chinese, 31.1 s | 1 | transcribe.cpp | 26.5 | 7.13 |
| 2B | Chinese, 31.1 s | 8 | tsplash | 44.7 | 3.75 |
| 2B | Chinese, 31.1 s | 8 | tsplash, draft | 44.9 | 3.85 |
| 2B | Chinese, 31.1 s | 8 | transcribe.cpp | 28.2 | 7.37 |
| Nano | English, 35.3 s | 1 | tsplash | 22.1 | 2.15 |
| Nano | English, 35.3 s | 1 | tsplash, draft | 23.2 | 1.34 |
| Nano | English, 35.3 s | 1 | transcribe.cpp | 18.1 | 3.09 |
| Nano | Chinese, 31.1 s | 1 | tsplash | 23.4 | 1.56 |
| Nano | Chinese, 31.1 s | 1 | tsplash, draft | 27.9 | 1.02 |
| Nano | Chinese, 31.1 s | 1 | transcribe.cpp | 20.3 | 2.38 |
| Nano | Chinese, 31.1 s | 8 | tsplash | 33.1 | 0.86 |
| Nano | Chinese, 31.1 s | 8 | tsplash, draft | 38.8 | 0.98 |
| Nano | Chinese, 31.1 s | 8 | transcribe.cpp | 21.9 | 2.47 |

A draft adds about 40 MB. It saved energy one recording at a time, and cost slightly more in a batch of 8. tsplash's
peaks were mostly higher than transcribe.cpp's, but it finished sooner and used less energy.

```sh
make build/monitor.dylib
bench/resources.py --model DIR --draft DIR --audio en:dots.wav --audio zh:zh-long.wav \
    --gguf FILE --transcribe-cli PATH --batch 1 8
```

## Tests

```sh
make test                                 # no model needed
make model-test MODEL=DIR [DRAFT=DIR]     # minutes
```

The first covers features, splitting, joining, the tokenizer, file parsing and
every projection kernel against the CPU. The second covers transcripts against
Transformers, short and long, equal tokens at every batch size and with a draft,
and the draft pass against its `parity.safetensors`.
`tests/make_reference.py` regenerates `tests/data`.

## Layout

| Path | Contents |
| --- | --- |
| `src/asr_model.hpp` | The interface a model implements; `asr_model.mm` picks one by `model_type` |
| `src/cohere/` | Cohere Transcribe 2: features, encoder, decoder, draft, tokenizer |
| `src/core/` | Metal, safetensors and audio files |
| `kernels/` | Metal kernels; `kernels/splash/` holds those copied from Splash |

## Sources and licence

Apache-2.0, in [LICENSE](LICENSE). From Splash (Apache-2.0), commit
`9b9c018a3c98277a1c245917b24a96858ec18f5a`: the files in `kernels/splash/`, each
with a note of its changes, and the design of the dense tile in
`kernels/encoder.metal` and of the split projections in `kernels/decoder.metal`.
Splash's pull request 1306 (`cc89cc871a4010f548f73f2c2a88ddf8e2c04813`) served as a
reference for tensor names and layouts; none of its code is included.
