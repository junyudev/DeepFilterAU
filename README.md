# DeepFilterAU — real-time AI noise suppression Audio Unit for macOS

**DeepFilterNet3 speech denoising as an AU plugin for Apple Silicon Macs.** Removes fans, air
conditioners, chewing and other background noise from a microphone in real time, inside Audio
Hijack, Logic Pro, GarageBand or any other AUv2 host. Runs **4× faster than the official
DeepFilterNet runtime with zero memory allocations on the audio thread**. Free, local, open source.

[![macOS 15+](https://img.shields.io/badge/macOS-15%2B-black)](#install)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-arm64-black)](#install)
[![Audio Unit v2](https://img.shields.io/badge/plugin-Audio%20Unit%20v2-blue)](#use-it-in-audio-hijack)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-green)](#license)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/spectrogram-dark.png">
  <img alt="Spectrograms of noisy speech before and after DeepFilterAU: the air-conditioner noise floor and most of the crisp-chewing bursts disappear while the voice harmonics stay intact" src="docs/spectrogram-light.png">
</picture>

Listen (12 s, MP3): [noisy input](demo/noisy.mp3) ·
[DFN3, 20 dB](demo/dfn3-20db.mp3) ·
[DFN3, maximum](demo/dfn3-unlimited.mp3) ·
[DFN3 Low Latency, 20 dB](demo/dfn3-low-latency-20db.mp3)

Every clip above was rendered by the plugin itself; [`tools/make_demo.py`](tools/make_demo.py)
rebuilds them from public-domain speech and CC0 noise.

## Performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/benchmark-dark.png">
  <img alt="Compute time per 10 ms of audio for DeepFilterNet3: official libDF runtime 1.43 ms mean and 3.82 ms at the 99th percentile with 2,154 allocations per hop; the existing Core ML conversion on BNNSGraph 0.44 and 1.24 ms with 2 allocations; DeepFilterAU 0.33 and 0.80 ms with zero allocations" src="docs/benchmark-light.png">
</picture>

Same model, same machine, same input, measured inside the same Audio Unit shell on a real-time
thread paced like a CoreAudio I/O thread (M4 Max, 30 s per run):

| DeepFilterNet3, called on the audio thread | Mean | 99th pct. | Worst | Worst at 128-frame buffers | Allocations per 10 ms |
|---|---|---|---|---|---|
| Official runtime (libDF / tract) | 1.43 ms | 3.82 ms | 4.74 ms | **126 % of the buffer: dropout** | 2,154 |
| Existing Core ML conversion on BNNSGraph | 0.44 ms | 1.24 ms | 1.64 ms | 43 % | 2 |
| **DeepFilterAU** | **0.33 ms** | **0.80 ms** | **0.94 ms** | **42 %** | **0** |

| Low-latency model | Mean | 99th pct. | Worst | Worst at 128-frame buffers | Allocations per 10 ms |
|---|---|---|---|---|---|
| Official runtime (libDF / tract) | 2.24 ms | 5.97 ms | 7.60 ms | **228 % of the buffer: dropouts** | 2,371 |
| **DeepFilterAU** | **0.71 ms** | **1.97 ms** | **2.74 ms** | **63 %** | **0** |

Times are compute per 512-frame callback, which carries one 10 ms hop. At 128-frame buffers a hop
has to fit into 2.7 ms; the official runtime overruns that budget, which you hear as clicks.
DeepFilterAU stays well inside it. The first baseline wraps libDF, the runtime behind the official
`deep-filter` CLI and LADSPA plugin. The second runs the existing streaming Core ML conversion
([kylehowells/DeepFilterNet-mlx](https://github.com/kylehowells/DeepFilterNet-mlx)) through this
plugin's own engine, which isolates what the graph optimizations below are worth.

**Latency.** The plugin reports 40 ms (DFN3) or 20 ms (DFN3 Low Latency) to the host: the model's
lookahead (30 / 10 ms) plus one 10 ms hop of buffering, which lets it accept any host buffer size.
Hosts compensate automatically.

**Accuracy.** Against the official runtime on the same input with attenuation unlimited, DFN3
output correlates at 1.00000 (difference −53.7 dB) and DFN3 Low Latency at 0.99993 (−38.6 dB, fp16).

## Features

- **State-of-the-art open model.** [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet), the
  same full-band (48 kHz) speech enhancement network used by the official `deep-filter` tool.
  Output matches it to a correlation of 1.00000.
- **Two variants.** `DFN3` (40 ms latency) for recording and streaming; `DFN3 Low Latency`
  (20 ms) for live monitoring and calls.
- **Real-time safe.** The network runs on Apple's
  [BNNSGraph](https://developer.apple.com/videos/play/wwdc2024/10211/) on the audio thread with
  zero allocations, locks or syscalls, verified with RealtimeSanitizer.
- **Fast.** About 0.33 ms of compute per 10 ms of audio for `DFN3` on an M4 Max: 4× less than the
  official runtime and about 3 % of one core. See [Performance](#performance).
- **One knob.** Attenuation Limit trades naturalness for silence.
- **Fail-safe.** The plugin sanitizes invalid samples before processing. If inference fails, it
  resets the model and plays latency-matched dry audio until fresh output is ready.
- **Local and private.** No network access, no account, no subscription.

## Install

Requires macOS 15 or later on Apple Silicon.

**Prebuilt:** download `DeepFilterAU-<version>-macos-arm64.zip` from
[Releases](../../releases), then:

```sh
unzip DeepFilterAU-*-macos-arm64.zip -d ~/Library/Audio/Plug-Ins/Components/
xattr -dr com.apple.quarantine ~/Library/Audio/Plug-Ins/Components/DeepFilterAU.component
killall -9 AudioComponentRegistrar   # make macOS rescan Audio Units
```

The bundle is ad-hoc signed, not notarized, hence the `xattr` step.

**From source** (Xcode 16 or later):

```sh
git clone --recursive https://github.com/junyudev/DeepFilterAU.git
cd DeepFilterAU
./build.sh --install
```

Restart your host app afterwards so it picks up the new plugin.

## Use it in Audio Hijack

1. In your session, open **Blocks › Audio Units** and drag **DeepFilterNet: DFN3** right after the
   input device (before EQ, compressors or levelers, so they see the cleaned signal).
2. Run the session at **48 kHz** (the model's native rate; at other rates the plugin passes audio
   through untouched).
3. Adjust **Attenuation Limit** by ear.

Other hosts work the same way: insert it as an audio effect on the microphone track.

## Parameters

| Parameter | Range | Default | |
|---|---|---|---|
| Attenuation Limit | 0–100 dB | 20 dB | Maximum noise reduction. 12–24 dB sounds natural for voice; 100 removes as much as possible but can sound dry. |
| Speech SNR | read-only | | The network's local speech-to-noise estimate. |
| Noise Removed | read-only | | How much level the plugin is currently taking out. |

Input channels are mixed to mono and the result is sent to every output channel.

## How it works

```mermaid
flowchart LR
    A[Host audio] --> B[Mono mix + sanitize] --> C[480-sample hop FIFO]
    C --> D["STFT (vDSP)"] --> E[ERB + complex features]
    E --> F["DeepFilterNet3 on BNNSGraph<br/>GRU and decoder state in, state out"]
    F --> G[ERB mask + deep filter] --> H[Attenuation limit] --> I[Inverse STFT, overlap-add]
    I --> J[Output FIFO] --> K[Host]
```

- **[`au/BnnsEngine.cpp`](au/BnnsEngine.cpp):** a C++ port of libDF's runtime around the network
  (feature normalization, LSNR-based stage selection, deep filtering, attenuation limit), using
  preallocated buffers only.
- **[`tools/convert_coreml.py`](tools/convert_coreml.py):** exports each model as a one-hop Core
  ML graph that BNNSGraph can execute fast and without allocating:
  - every convolution computes only the frames the newest output depends on (3 of 10 history
    frames on the ERB path), instead of the whole history window;
  - temporal convolutions are split into per-frame taps, because BNNS allocates scratch on every
    call when a multi-frame intermediate tensor is consumed;
  - GRUs are unrolled to a single cell step (`nn.GRU` lowers to a while-loop);
  - transposed convolutions are rewritten as zero-stuffing plus convolution;
  - the low-latency model's decoder context is carried as explicit state.

  The streaming graph is checked frame by frame against the upstream PyTorch modules. The
  low-latency weights, published only as ONNX, are recovered into PyTorch and checked against
  onnxruntime.
- **[`au/DeepFilterAU.cpp`](au/DeepFilterAU.cpp):** the AUv2 effect built on Apple's AudioUnitSDK,
  handling hop buffering, parameters, latency reporting and automatic fault recovery.

## FAQ

**How is this different from Krisp or NVIDIA Broadcast?** Both are excellent. NVIDIA Broadcast is
Windows-only. Krisp is a subscription app that works as a virtual microphone. DeepFilterAU is a
free insert effect that lives inside your audio chain.

**And Apple's Voice Isolation (`AUSoundIsolation`)?** It is also available as an Audio Unit and
works well. It reports about 76 ms of latency, versus 20–40 ms here. Try both and keep the one
you prefer.

**Why not run the official DeepFilterNet runtime in the plugin?** It is built for files and
servers, not audio threads: libDF's tract backend makes about 2,000 heap allocations per 10 ms hop
and, as measured above, overruns small buffers. Allocation on the audio thread is a classic cause of
dropouts. DeepFilterAU makes none, verified with RealtimeSanitizer.

**Can it remove clothing rustle and keyboard clicks?** It reduces many transient noises, as the
crisp-chewing bursts in the demo show. Noise that overlaps the voice in time is harder; a raised
Attenuation Limit helps at the cost of some naturalness.

**Sample rates other than 48 kHz?** Not yet; the plugin passes audio through at other rates.

## Development

```sh
./build.sh                                   # builds build/DeepFilterAU.component and build/tools/aubench
build/tools/aubench build/DeepFilterAU.component dfn3 in.wav out.wav --block random      # any buffer size
build/tools/aubench build/DeepFilterAU.component dfnl in.wav out.wav --block 128 --paced 20  # real-time cost
tools/rtsan.sh in.wav                        # RealtimeSanitizer (brew install llvm)
clang++ -std=c++23 -O2 tools/test_normalization.cpp build/obj/BnnsEngine.o -framework Accelerate -o build/tools/test_normalization
build/tools/test_normalization               # sustained tone with flush-to-zero enabled
auval -v aufx dfn3 DfNt && auval -v aufx dfnl DfNt   # Apple's Audio Unit validator
```

Regenerating the models and the demo needs Python 3.11:

```sh
python3.11 -m venv .venv && .venv/bin/pip install -r tools/requirements.txt
.venv/bin/python tools/convert_coreml.py --variant std --out models/DeepFilterNet3.mlpackage
.venv/bin/python tools/convert_coreml.py --variant ll  --out models/DeepFilterNet3-LL.mlpackage
.venv/bin/python tools/make_demo.py
```

Upstream model files and demo audio are downloaded on demand and verified by SHA-256
([`tools/sources.py`](tools/sources.py)).

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), like DeepFilterNet itself.
Third-party components and demo audio are listed in [NOTICE.md](NOTICE.md).

DeepFilterNet: Hendrik Schröter, Tobias Rosenkranz, Alberto N. Escalante-B., Andreas Maier,
[*DeepFilterNet: Perceptually Motivated Real-Time Speech Enhancement*](https://arxiv.org/abs/2305.08227), Interspeech 2023.

---

## 中文简介

**DeepFilterAU：macOS 上的实时 AI 降噪 Audio Unit 插件。** 它把开源的 DeepFilterNet3 语音降噪模型
做成了 AU 效果器，能在 Audio Hijack、Logic Pro、GarageBand 等宿主里实时去掉风扇、空调、咀嚼等背景噪声。
插件完全在本地运行，免费，不需要账号。

- 两个版本：`DFN3`（延迟 40 ms，适合录音、直播）和 `DFN3 Low Latency`（延迟 20 ms，适合实时监听、通话）。
- 基于苹果 BNNSGraph 推理，比官方 DeepFilterNet 运行时快 4 倍：在 M4 Max 上每 10 ms 音频只需约 0.33 ms 计算，
  音频线程上零内存分配（官方运行时每 10 ms 要分配 2000 多次）；128 帧小缓冲下官方运行时会超时爆音，本插件最坏只用 42% 的时间预算。
- 只有一个旋钮 Attenuation Limit：人声用 12–24 dB 最自然，调到 100 降噪最狠。
- 需要 macOS 15 及以上、Apple Silicon 芯片，会话采样率为 48 kHz。
