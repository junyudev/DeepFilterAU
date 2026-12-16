#!/usr/bin/env python3
"""Rebuild the README demo: noisy speech -> DeepFilterAU -> audio clips + spectrograms.

Inputs are pinned and license-clean (see sources.py): public-domain LibriVox speech, a CC0
crisps-eating recording, and a synthetic air-conditioner hum generated here. The audio is
processed by the built Audio Unit itself (build/DeepFilterAU.component via tools/aubench),
so the demo shows exactly what the plugin does.

Usage: python tools/make_demo.py   (after ./build.sh)
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).parent))
from sources import fetch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SR = 48000
BUNDLE = ROOT / "build/DeepFilterAU.component"
AUBENCH = ROOT / "build/tools/aubench"
WORK = ROOT / "build/demo"

RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
THEMES = {
    "light": {"surface": "#fcfcfb", "ink": "#2b2b29", "muted": "#6b6a66", "cmap": ["#fcfcfb", *RAMP]},
    "dark": {"surface": "#1a1a19", "ink": "#ecebe7", "muted": "#a3a29d", "cmap": ["#1a1a19", *RAMP[::-1]]},
}


def ffmpeg_read(path: Path, start: float | None = None, dur: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error"]
    if start is not None:
        cmd += ["-ss", str(start)]
    if dur is not None:
        cmd += ["-t", str(dur)]
    cmd += ["-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, np.float32).copy()


def ffmpeg_write(path: Path, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    args = ["-c:a", "libmp3lame", "-b:a", "128k"] if path.suffix == ".mp3" else ["-c:a", "pcm_f32le"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", *args, str(path)],
                   input=x.astype(np.float32).tobytes(), check=True)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)) + 1e-12)


def air_conditioner(n: int, rng: np.random.Generator) -> np.ndarray:
    """Broadband fan rumble (brown + pink-ish noise) with a faint mains hum."""
    white = rng.standard_normal(n)
    brown = np.cumsum(white)
    brown -= np.convolve(brown, np.ones(4800) / 4800, mode="same")  # remove drift (< ~10 Hz)
    spec = np.fft.rfft(white)
    f = np.fft.rfftfreq(n, 1 / SR)
    rolloff = 1 / (1 + (f / 2500) ** 2)  # fans are dark: energy falls off smoothly above a few kHz
    pink = np.fft.irfft(spec / np.sqrt(np.maximum(f, 40.0)) * rolloff, n)
    t = np.arange(n) / SR
    hum = sum(np.sin(2 * np.pi * 100 * k * t) / k for k in (1, 2, 3))
    x = brown / rms(brown) + 0.8 * pink / rms(pink) + 0.15 * hum / rms(hum)
    return x / rms(x)


def make_noisy() -> np.ndarray:
    rng = np.random.default_rng(7)
    speech = ffmpeg_read(fetch("art_of_war_01-02.mp3"), start=40.0, dur=12.3)
    speech /= rms(speech)
    n = len(speech)
    noise = air_conditioner(n, rng) * 10 ** (-5 / 20)  # 5 dB SNR against the speech
    crisps = ffmpeg_read(fetch("crisps_freesound_573577.wav"))
    crisps /= rms(crisps)
    for at in (2.4, 8.2):  # two bursts of chewing over the speech
        i = int(at * SR)
        seg = crisps[: n - i] * 10 ** (-1 / 20)
        noise[i : i + len(seg)] += seg
    noisy = speech + noise
    return noisy * (10 ** (-1 / 20) / np.abs(noisy).max())


def run_au(noisy_wav: Path, subtype: str, atten: float, out_wav: Path) -> np.ndarray:
    res = subprocess.run([str(AUBENCH), str(BUNDLE), subtype, str(noisy_wav), str(out_wav), "--block", "512",
                          "--atten", str(atten)], check=True, capture_output=True, text=True)
    latency = int(re.search(r"latency_samples (\d+)", res.stdout).group(1))
    y = ffmpeg_read(out_wav)
    return y[latency : latency + len(ffmpeg_read(noisy_wav))]


def spectrogram(x: np.ndarray) -> np.ndarray:
    n_fft, hop = 1024, 256
    win = np.hanning(n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (n_fft // 2, n_fft // 2)), n_fft)[::hop]
    return 20 * np.log10(np.abs(np.fft.rfft(frames * win, axis=1)).T + 1e-9)


def plot(panels: list[tuple[str, np.ndarray]], theme: str, out: Path) -> None:
    th = THEMES[theme]
    cmap = LinearSegmentedColormap.from_list("ramp", th["cmap"])
    specs = [spectrogram(x) for _, x in panels]
    top = max(s.max() for s in specs)
    fmax = 12000
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.15 * len(panels) + 0.4), sharex=True, dpi=130)
    fig.patch.set_facecolor(th["surface"])
    for ax, (title, _), s in zip(axes, panels, specs):
        bins = int(s.shape[0] * fmax / (SR / 2))
        dur = s.shape[1] * 256 / SR
        ax.imshow(s[:bins], origin="lower", aspect="auto", cmap=cmap, vmin=top - 80, vmax=top - 5,
                  extent=(0, dur, 0, fmax / 1000), interpolation="antialiased")
        ax.set_facecolor(th["surface"])
        ax.set_title(title, loc="left", fontsize=10.5, color=th["ink"], pad=6, fontweight="medium")
        ax.set_ylabel("kHz", color=th["muted"], fontsize=8.5)
        ax.tick_params(colors=th["muted"], labelsize=8, length=0)
        ax.set_yticks([0, 4, 8, 12])
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[-1].set_xlabel("Time (s)", color=th["muted"], fontsize=8.5)
    fig.tight_layout(h_pad=1.2)
    fig.savefig(out, facecolor=th["surface"])
    plt.close(fig)
    # A one-hue ramp needs few colors; quantizing keeps the README image small.
    from PIL import Image

    Image.open(out).convert("RGB").quantize(colors=128, dither=Image.Dither.NONE).save(out, optimize=True)


def main() -> None:
    if not BUNDLE.exists() or not AUBENCH.exists():
        sys.exit("build first: ./build.sh")
    WORK.mkdir(parents=True, exist_ok=True)
    noisy = make_noisy()
    noisy_wav = WORK / "noisy.wav"
    ffmpeg_write(noisy_wav, noisy)
    outputs = {
        "noisy": noisy,
        "dfn3-20db": run_au(noisy_wav, "dfn3", 20, WORK / "dfn3-20.wav"),
        "dfn3-unlimited": run_au(noisy_wav, "dfn3", 100, WORK / "dfn3-100.wav"),
        "dfn3-low-latency-20db": run_au(noisy_wav, "dfnl", 20, WORK / "dfnl-20.wav"),
    }
    for name, x in outputs.items():
        ffmpeg_write(ROOT / "demo" / f"{name}.mp3", x)
    panels = [
        ("Noisy input  ·  speech + air conditioner + eating crisps", outputs["noisy"]),
        ("DFN3  ·  Attenuation Limit 20 dB (default)", outputs["dfn3-20db"]),
        ("DFN3  ·  Attenuation Limit 100 dB (maximum)", outputs["dfn3-unlimited"]),
    ]
    for theme in THEMES:
        plot(panels, theme, ROOT / "docs" / f"spectrogram-{theme}.png")
    print("wrote demo/*.mp3 and docs/spectrogram-*.png")


if __name__ == "__main__":
    main()
