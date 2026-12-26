# tsplash

A speech recognition engine for Apple silicon, built around the model, in the
style of [Splash](https://github.com/incoai/splash): C++ and Objective-C++ with
hand-written Metal kernels, and no other dependencies.

It runs Cohere Transcribe 2, [2B](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
and [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), from the
official BF16 safetensors: all 14 languages or automatic detection, verbatim or
clean, audio of any length, several recordings at once, and speculative decoding.
Word timestamps are not implemented.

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

The decoder's weights are quantised to int8 at load (a scale per 64 inputs);
`--weights bf16` keeps them as they are. The encoder always runs in BF16.

Tested only on an M5 Pro. GPUs without neural accelerators (before M5) take
other kernels, which the unit tests cover, but no such Mac has been tried.

## Accuracy

Against the transcripts that the checkpoints ship (`tests/samples.json`:
Transformers in FP32, 28 FLEURS clips in both styles):

| Model | Decoder | Identical | Character error rate |
| --- | --- | ---: | ---: |
| 2B | int8 | 54 of 56 | 0.020% |
| 2B | BF16 | 54 of 56 | 0.020% |
| Nano | int8 | 54 of 56 | 0.039% |
| Nano | BF16 | 55 of 56 | 0.010% |

The differences are a comma or a full stop, and one French word. Each is at the
token where Transformers itself is least decided: its two best tokens are
0.0006 to 0.031 logits apart there, where the median token's are 8 to 12.

## Speed

M5 Pro (20 GPU cores), macOS 27.0.1, 2026-12-26; medians of 9 runs (4 for
batches), the engines taking turns. transcribe.cpp is `fcdf11ce` with Q8_0
weights on Metal. Milliseconds a recording:

| Model | Recording | Batch | Engine | Encoder | Decoder | Total |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| 2B | English, 35.3 s | 1 | tsplash | 109.3 | 120.9 | **237.2** |
| | | | transcribe.cpp | 203.3 | 183.4 | 390.0 |
| 2B | Chinese, 31.1 s | 1 | tsplash | 79.5 | 81.7 | **167.0** |
| | | | transcribe.cpp | 160.8 | 118.6 | 281.9 |
| 2B | Chinese, 31.1 s | 8 | tsplash | 92.5 | 17.3 | **110.4** |
| | | | transcribe.cpp | 215.1 | 156.7 | 375.1 |
| Nano | English, 35.3 s | 1 | tsplash | 26.0 | 66.7 | **98.3** |
| | | | transcribe.cpp | 66.5 | 107.6 | 176.9 |
| Nano | Chinese, 31.1 s | 1 | tsplash | 17.7 | 45.1 | **67.1** |
| | | | transcribe.cpp | 52.3 | 70.6 | 124.9 |
| Nano | Chinese, 31.1 s | 8 | tsplash | 17.7 | 8.6 | **26.7** |
| | | | transcribe.cpp | 44.4 | 68.8 | 115.7 |

tsplash's total is wall-clock time; transcribe.cpp's is the sum of its stages.
The recordings are transcribe.cpp's `samples/dots.wav` and `samples/zh-long.wav`.
Under a sustained load the GPU slows down: the 2B's encoder went from 79 to
114 ms within twelve runs back to back, which also shows in its batch of 8.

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

Trained drafts: [2B](https://huggingface.co/pycxxx/cohere-transcribe-2.0-dflash) and
[Nano](https://huggingface.co/pycxxx/cohere-transcribe-2.0-nano-dflash). With them and 7 proposals (the default), on the
same Mac, 2026-12-26. Milliseconds a recording, medians of 6 runs; for the FLEURS
row, means over the checkpoints' 28 clips (14 languages, test split, language
detected), 2 runs each:

| Model | Recording | Batch | Decoder, plain | Decoder, draft | Total, plain | Total, draft |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2B | English, 35.3 s | 1 | 119.7 | 32.0 | 233.8 | **145.2** |
| 2B | Chinese, 31.1 s | 1 | 79.7 | 20.2 | 162.4 | **102.3** |
| 2B | FLEURS, 28 clips | 1 | 62.9 | 19.5 | 114.3 | **70.9** |
| 2B | English, 35.3 s | 8 | 35.2 | 17.6 | 144.9 | **127.5** |
| 2B | Chinese, 31.1 s | 8 | 15.0 | 9.1 | 94.0 | **88.2** |
| Nano | English, 35.3 s | 1 | 67.2 | 25.4 | 97.5 | **56.0** |
| Nano | Chinese, 31.1 s | 1 | 45.3 | 16.3 | 66.4 | **37.5** |
| Nano | FLEURS, 28 clips | 1 | 35.3 | 13.6 | 49.1 | **27.3** |
| Nano | English, 35.3 s | 8 | 19.8 | 13.8 | 46.7 | **40.6** |
| Nano | Chinese, 31.1 s | 8 | 8.5 | 7.3 | 26.6 | **25.4** |

The transcripts were the same with and without the draft in every run. More
proposals (11 or 15) were slower than 7 in every row, and in batches of 8, 15 were
slower than no draft in three of the four rows.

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
