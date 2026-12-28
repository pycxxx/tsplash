# tsplash

Fast speech recognition on Apple silicon. tsplash runs
[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) on the Mac's GPU, up to
**4 times as fast as transcribe.cpp**.

- 14 languages, detected automatically: ar de el en es fr it ja ko nl pl pt vi zh
- Recordings of any length, in any audio format macOS can read
- Optional draft models that make it faster without changing the transcript

Word timestamps and speaker labels are not implemented.

## Install

Needs an Apple silicon Mac with macOS 26.4 or later.

```sh
brew install pycxxx/tap/tsplash
```

## Use

Download a model and its draft once, with Hugging Face's `hf` (`brew install hf`):

```sh
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir nano
hf download pycxxx/cohere-transcribe-2.0-nano-dflash --local-dir nano-draft
```

Then transcribe:

```sh
tsplash --model nano --draft nano-draft recording.mp3
```

| Option | |
| --- | --- |
| `--language en` | Set the language instead of detecting it |
| `--clean` | Ask the model to leave out fillers and repetitions |
| `--json` | Print tokens and timing too |

`tsplash --help` lists the rest.

## Models

| | Model | Draft |
| --- | --- | --- |
| **2B**, more accurate | [cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | [cohere-transcribe-2.0-dflash](https://huggingface.co/pycxxx/cohere-transcribe-2.0-dflash) |
| **Nano**, faster and smaller | [cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | [cohere-transcribe-2.0-nano-dflash](https://huggingface.co/pycxxx/cohere-transcribe-2.0-nano-dflash) |

Use each draft only with the model in its row. Other models, such as Whisper, are not supported. The drafts are
experimental.

## Speed

Measured on a **MacBook Pro with an M5 Pro (20 GPU cores), 64 GB of memory and macOS 27.0.1**. Time to transcribe one
recording, and how much faster that is than transcribe.cpp:

| Model | Recording | transcribe.cpp | tsplash | tsplash with a draft |
| --- | --- | ---: | ---: | ---: |
| 2B | English, 35 s | 384 ms | 228 ms, 68% faster | **126 ms, 206% faster** |
| 2B | Chinese, 31 s | 274 ms | 161 ms, 71% faster | **95 ms, 189% faster** |
| Nano | English, 35 s | 180 ms | 97 ms, 86% faster | **45 ms, 304% faster** |
| Nano | Chinese, 31 s | 128 ms | 68 ms, 89% faster | **34 ms, 274% faster** |

100% faster is half the time. The draft alone adds 69 to 118% here, but only 4 to 23% when 8 recordings are
decoded together. No other Mac has been tested.

With a draft, the 2B needs up to about 3 GB of memory and Nano 1.2 GB.

[docs/benchmarks.md](docs/benchmarks.md) has the method, accuracy, batches, memory and power.

## More

- [Building from source, tests and layout](docs/development.md)
- [How the drafts are trained](https://github.com/pycxxx/cohere-transcribe-2.0-dflash)

Apache-2.0, in [LICENSE](LICENSE). Some kernels are from [Splash](https://github.com/incoai/splash); see
[sources](docs/development.md#sources-and-licence).
