# tsplash

Fast speech recognition on Apple silicon. tsplash runs
[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) on the Mac's GPU, about
**3 to 4 times as fast as transcribe.cpp** and **2.4 to 3.6 times as fast as mlx-audio**.

- 14 languages, detected automatically: ar de el en es fr it ja ko nl pl pt vi zh
- Word timestamps and subtitles
- Recordings of any length, in any audio format macOS can read
- Optional draft models that make it faster without changing the transcript

Speaker labels are not implemented.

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
| `--with-timestamps` | Time each word (each token, mostly a character, in Chinese and Japanese); needs `--format=json` |
| `--format=srt` | Print subtitles |
| `--format=json` | Print tokens and timing too |

`tsplash --help` lists the rest.

## Models

| | Model | Draft |
| --- | --- | --- |
| **2B**, more accurate | [cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | [cohere-transcribe-2.0-dflash](https://huggingface.co/pycxxx/cohere-transcribe-2.0-dflash) |
| **Nano**, faster and smaller | [cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | [cohere-transcribe-2.0-nano-dflash](https://huggingface.co/pycxxx/cohere-transcribe-2.0-nano-dflash) |

Use each draft only with the model in its row. Other models, such as Whisper, are not supported. The drafts are
experimental.

## Speed

Measured on a **MacBook Pro with an M5 Pro (20 GPU cores), 64 GB of memory and macOS 27.0.1**, all with 8-bit weights.
Time to transcribe one recording, and how much faster tsplash is with a draft:

| Model | Recording | transcribe.cpp | mlx-audio | tsplash | tsplash with a draft | Faster than transcribe.cpp | Faster than mlx-audio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2B | English, 35 s | 380 ms | 339 ms | 227 ms | **126 ms** | **202%** | **169%** |
| 2B | Chinese, 31 s | 269 ms | 230 ms | 160 ms | **95 ms** | **184%** | **142%** |
| Nano | English, 35 s | 176 ms | 162 ms | 96 ms | **44 ms** | **298%** | **265%** |
| Nano | Chinese, 31 s | 126 ms | 105 ms | 67 ms | **34 ms** | **272%** | **211%** |

100% faster is half the time. A whole command, loading included:

| 40-minute Chinese podcast, 2B | Time |
| --- | ---: |
| transcribe.cpp | 30.5 s |
| mlx-audio | 29.4 s |
| tsplash with a draft, one chunk at a time | 10.1 s |
| tsplash with a draft, 8 chunks at a time (default) | **8.9 s** |

The draft alone adds 68 to 116% on the short recordings, but only 4 to 23% when 8 recordings are decoded together. No
other Mac has been tested.

With a draft, the 2B needs up to about 3 GB of memory and Nano 1.2 GB.

[docs/benchmarks.md](docs/benchmarks.md) has the method, accuracy, batches, memory and power.

## More

- [Building from source, tests and layout](docs/development.md)
- [How the drafts are trained](https://github.com/pycxxx/cohere-transcribe-2.0-dflash)

Apache-2.0, in [LICENSE](LICENSE). Some kernels are from [Splash](https://github.com/incoai/splash); see
[sources](docs/development.md#sources-and-licence). tsplash is an independent
project, not affiliated with or endorsed by Splash, Inco AI or Cohere.
