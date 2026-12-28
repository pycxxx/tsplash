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
| [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (Nano) | [pycxxx/cohere-transcribe-2.0-nano-dflash](https://huggingface.co/pycxxx/cohere-transcribe-2.0-nano-dflash) | 1,623 hours, mostly spontaneous speech |

A draft makes decoding faster and does not change the transcript. Each works only with the
model in its row. Both models and both drafts cover the same 14 languages: ar de el en es
fr it ja ko nl pl pt vi zh. No other model is supported: `--model` needs a `config.json` with the
`model_type` `cohere_asr_v2`, and `--draft` one with `cohere_asr_v2_dflash`.

## Compared with transcribe.cpp

One recording at a time, tsplash with a draft is **189 to 206% faster than transcribe.cpp** on the 2B and
**274 to 304% faster** on Nano; without a draft, 68 to 71% and 86 to 89%.

| Model | Recording | Batch | transcribe.cpp | tsplash, no draft | tsplash, with a draft |
| --- | --- | ---: | ---: | ---: | ---: |
| 2B | English, 35.3 s | 1 | 383.9 ms | 228.1 ms, 68% faster | **125.5 ms, 206% faster** |
| 2B | Chinese, 31.1 s | 1 | 274.2 ms | 160.6 ms, 71% faster | **95.0 ms, 189% faster** |
| 2B | Chinese, 31.1 s | 8 | 266.0 ms | 90.7 ms, 193% faster | **85.4 ms, 211% faster** |
| Nano | English, 35.3 s | 1 | 180.0 ms | 97.0 ms, 86% faster | **44.5 ms, 304% faster** |
| Nano | Chinese, 31.1 s | 1 | 127.7 ms | 67.7 ms, 89% faster | **34.1 ms, 274% faster** |
| Nano | Chinese, 31.1 s | 8 | 120.6 ms | 26.9 ms, 348% faster | **25.9 ms, 366% faster** |

Faster means speed: 100% faster is half the time. Total time to transcribe a recording against transcribe.cpp
`fcdf11ce` with Q8_0 weights, on a MacBook Pro with an M5 Pro (20 GPU cores) and 64 GB of memory.
The times are under [Speed](#speed) and [Speculative decoding](#speculative-decoding).

## Install

Needs an Apple silicon Mac with macOS 26.4 or later.

```sh
brew install pycxxx/tap/tsplash
```

Or build it, with Xcode's command line tools: `make`, then `make install` or run `build/tsplash`. The kernels are
embedded as source and compiled by macOS on first use, so no Metal toolchain is needed.

## Use

The models are downloaded separately, here with Hugging Face's `hf` (`brew install hf`):

```sh
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir nano
tsplash --model nano --language en recording.wav
tsplash --model nano --clean *.wav                  # language detected

hf download pycxxx/cohere-transcribe-2.0-nano-dflash --local-dir nano-draft
tsplash --model nano --draft nano-draft --json a.wav # same text, faster; with timing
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

**Why a draft listens to the audio.** A language model's draft can guess the next words from the text so far. In speech
recognition the next words are decided by audio that has not been transcribed yet, and the decoder's hidden states say
little about it, as it looks the audio up one token at a time. So these drafts also read the encoder's output, through
the keys and values the decoder has already computed from it. In a small test with the 2B, the same 5-layer DFlash 2 draft
had 1.75 tokens accepted a pass on read speech without the audio and 7.00 with it.

`--draft` takes a directory in the format of the
[cohere-transcribe-2.0-dflash](https://github.com/pycxxx/cohere-transcribe-2.0-dflash)
repository (`docs/draft-format.md` there, version 2): DFlash 2 with cross-attention to
the encoder added. A draft for another model or format version is refused; the target's
exact revision is not checked. The tokens are always those of plain greedy decoding,
because a row's arithmetic does not depend on the rows beside it; `make model-test`
checks this.

With the drafts under [Supported models](#supported-models) and 15 proposals (the default), on the
same Mac, 2026-12-28. Milliseconds a recording, medians of 6 runs; for the FLEURS
row, means over the checkpoint's 28 clips (14 languages, test split, language
detected), 2 runs each:

| Model | Recording | Batch | Decoder, plain | Decoder, draft | Total, plain | Total, draft |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2B | English, 35.3 s | 1 | 123.2 | 21.2 | 228.1 | **125.5** |
| 2B | Chinese, 31.1 s | 1 | 80.2 | 15.9 | 160.6 | **95.0** |
| 2B | FLEURS, 28 clips | 1 | 65.1 | 14.5 | 112.2 | **61.5** |
| 2B | English, 35.3 s | 8 | 35.0 | 16.4 | 135.0 | **116.4** |
| 2B | Chinese, 31.1 s | 8 | 14.9 | 9.8 | 90.7 | **85.4** |
| Nano | English, 35.3 s | 1 | 67.6 | 14.8 | 97.0 | **44.5** |
| Nano | Chinese, 31.1 s | 1 | 45.5 | 12.6 | 67.7 | **34.1** |
| Nano | FLEURS, 28 clips | 1 | 36.5 | 10.8 | 49.3 | **23.4** |
| Nano | English, 35.3 s | 8 | 19.9 | 11.4 | 45.4 | **37.0** |
| Nano | Chinese, 31.1 s | 8 | 8.7 | 7.6 | 26.9 | **25.9** |

The transcripts were the same with and without the draft in every run. `--draft-tokens 7`
was slower one recording at a time (134.4, 99.7 and 64.5 ms in total on the 2B; 50.3, 36.9 and 25.4 on
Nano) and slightly faster in batches of 8 (115.9 and 84.9; 36.6 and 25.0).

## Memory

Same Mac and transcribe.cpp build. "Draft" is with 15 proposals.

| Model | Recording | Batch | Engine | Footprint, GB | Metal, GB |
| --- | --- | ---: | --- | ---: | ---: |
| 2B | English, 35.3 s | 1 | tsplash | 2.63 | 2.36 |
| 2B | English, 35.3 s | 1 | tsplash, draft | 2.71 | 2.43 |
| 2B | English, 35.3 s | 1 | transcribe.cpp | 0.26 | 2.62 |
| 2B | Chinese, 31.1 s | 1 | tsplash | 2.63 | 2.36 |
| 2B | Chinese, 31.1 s | 1 | tsplash, draft | 2.71 | 2.43 |
| 2B | Chinese, 31.1 s | 1 | transcribe.cpp | 0.25 | 2.61 |
| 2B | Chinese, 31.1 s | 8 | tsplash | 2.93 | 2.62 |
| 2B | Chinese, 31.1 s | 8 | tsplash, draft | 3.06 | 2.73 |
| 2B | Chinese, 31.1 s | 8 | transcribe.cpp | 0.28 | 2.61 |
| Nano | English, 35.3 s | 1 | tsplash | 0.89 | 0.64 |
| Nano | English, 35.3 s | 1 | tsplash, draft | 0.97 | 0.70 |
| Nano | English, 35.3 s | 1 | transcribe.cpp | 0.21 | 0.77 |
| Nano | Chinese, 31.1 s | 1 | tsplash | 0.89 | 0.64 |
| Nano | Chinese, 31.1 s | 1 | tsplash, draft | 0.96 | 0.70 |
| Nano | Chinese, 31.1 s | 1 | transcribe.cpp | 0.21 | 0.76 |
| Nano | Chinese, 31.1 s | 8 | tsplash | 1.05 | 0.78 |
| Nano | Chinese, 31.1 s | 8 | tsplash, draft | 1.17 | 0.88 |
| Nano | Chinese, 31.1 s | 8 | transcribe.cpp | 0.23 | 0.76 |

**Footprint** is the process's peak memory as macOS counts it, loading included. It leaves out weights used straight
from a mapped file, as transcribe.cpp does; **Metal**, the peak of all GPU buffers, includes them. The two overlap,
so do not add them.

## GPU power

**GPU peak** is the highest average power over
500 ms, and **GPU energy** is per recording, without loading. Both are the whole GPU's. GPU utilisation peaked at 95 to
100%, but at 81% for Nano with the draft on one Chinese recording.

| Model | Recording | Batch | Engine | GPU peak, W | GPU energy, J |
| --- | --- | ---: | --- | ---: | ---: |
| 2B | English, 35.3 s | 1 | tsplash | 30.4 | 6.45 |
| 2B | English, 35.3 s | 1 | tsplash, draft | 37.4 | 4.80 |
| 2B | English, 35.3 s | 1 | transcribe.cpp | 26.9 | 8.83 |
| 2B | Chinese, 31.1 s | 1 | tsplash | 32.7 | 5.15 |
| 2B | Chinese, 31.1 s | 1 | tsplash, draft | 42.7 | 4.12 |
| 2B | Chinese, 31.1 s | 1 | transcribe.cpp | 26.9 | 6.89 |
| 2B | Chinese, 31.1 s | 8 | tsplash | 50.0 | 4.01 |
| 2B | Chinese, 31.1 s | 8 | tsplash, draft | 50.5 | 4.19 |
| 2B | Chinese, 31.1 s | 8 | transcribe.cpp | 26.9 | 7.11 |
| Nano | English, 35.3 s | 1 | tsplash | 22.3 | 2.08 |
| Nano | English, 35.3 s | 1 | tsplash, draft | 27.9 | 1.23 |
| Nano | English, 35.3 s | 1 | transcribe.cpp | 17.1 | 2.88 |
| Nano | Chinese, 31.1 s | 1 | tsplash | 24.0 | 1.57 |
| Nano | Chinese, 31.1 s | 1 | tsplash, draft | 24.7 | 1.07 |
| Nano | Chinese, 31.1 s | 1 | transcribe.cpp | 18.3 | 2.25 |
| Nano | Chinese, 31.1 s | 8 | tsplash | 35.2 | 0.90 |
| Nano | Chinese, 31.1 s | 8 | tsplash, draft | 41.8 | 1.06 |
| Nano | Chinese, 31.1 s | 8 | transcribe.cpp | 20.1 | 2.32 |

Either draft adds about 60 MB of GPU memory, 105 MB in a batch of 8. It saved energy one recording at a time, and cost
more in a batch of 8. tsplash's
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

Apache-2.0, in [LICENSE](LICENSE). From Splash (Apache-2.0), commit
`9b9c018a3c98277a1c245917b24a96858ec18f5a`: the files in `kernels/splash/`, each
with a note of its changes, and the design of the dense tile in
`kernels/encoder.metal` and of the split projections in `kernels/decoder.metal`.
Splash's pull request 1306 (`cc89cc871a4010f548f73f2c2a88ddf8e2c04813`) served as a
reference for tensor names and layouts; none of its code is included.
