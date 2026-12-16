#!/usr/bin/env python3
"""Draw docs/benchmark-{light,dark}.png from the measurements in README › Performance.

Numbers come from tools/aubench with `--block 512 --paced 30` (real-time thread, paced like a
CoreAudio I/O thread) on an M4 Max, input demo/noisy.mp3 looped to 60 s. Allocations per hop
are the difference in malloc-family calls between a 12 s and a 60 s render.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent

# runtime label, allocations per 10 ms hop, mean ms, p99 ms  (DFN3, 512-frame buffer)
ROWS = [
    ("Official runtime\n(libDF / tract)", "2,154 allocations per hop", 1.43, 3.82),
    ("Core ML model as-is\non BNNSGraph", "2 allocations per hop", 0.44, 1.24),
    ("DeepFilterAU", "0 allocations per hop", 0.33, 0.80),
]
THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", muted="#52514e", grid="#e6e5e1", mean="#2a78d6", p99="#eb6834"),
    "dark": dict(surface="#1a1a19", ink="#f0efec", muted="#c3c2b7", grid="#383835", mean="#3987e5", p99="#d95926"),
}


def bar(ax, y, width, height, color, surface):
    # Rounded data end; the bar starts left of the axis so the clipped baseline end is square.
    # A thin surface-colored ring keeps the paired bars visibly apart.
    ax.add_patch(FancyBboxPatch((-0.3, y), width + 0.3, height, boxstyle="round,pad=0,rounding_size=0.06",
                                mutation_aspect=1 / 9, facecolor=color, edgecolor=surface, linewidth=1.2))


def plot(theme: str) -> None:
    th = THEMES[theme]
    fig, ax = plt.subplots(figsize=(9, 3.9), dpi=150)
    fig.patch.set_facecolor(th["surface"])
    ax.set_facecolor(th["surface"])
    h = 0.32
    for i, (name, allocs, mean, p99) in enumerate(ROWS):
        y = len(ROWS) - 1 - i
        bar(ax, y + 0.02, mean, h, th["mean"], th["surface"])
        bar(ax, y - h - 0.02, p99, h, th["p99"], th["surface"])
        ax.text(mean + 0.05, y + 0.02 + h / 2, f"{mean:.2f} ms", va="center", fontsize=9, color=th["ink"])
        ax.text(p99 + 0.05, y - 0.02 - h / 2, f"{p99:.2f} ms", va="center", fontsize=9, color=th["ink"])
        weight = "bold" if name == "DeepFilterAU" else "normal"
        ax.text(-0.12, y + 0.08, name, ha="right", va="center", fontsize=9.5, color=th["ink"], fontweight=weight,
                linespacing=1.15)
        ax.text(-0.12, y - 0.42, allocs, ha="right", va="center", fontsize=8, color=th["muted"])
    ax.set_xlim(0, 4.4)
    ax.set_ylim(-0.75, len(ROWS) - 0.4)
    ax.set_yticks([])
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.xaxis.grid(True, color=th["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=th["muted"], labelsize=8.5, length=0)
    ax.set_xlabel("Milliseconds of compute per 10 ms of audio  (lower is better)", color=th["muted"], fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.01, 0.95, "DeepFilterNet3 on the audio thread · M4 Max · 512-frame buffer", fontsize=11,
             color=th["ink"])
    handles = [plt.Rectangle((0, 0), 1, 1, color=th["mean"]), plt.Rectangle((0, 0), 1, 1, color=th["p99"])]
    leg = fig.legend(handles, ["Mean", "99th percentile"], loc="upper right", bbox_to_anchor=(0.99, 0.985), ncol=2,
                     frameon=False, fontsize=9, handlelength=1, handleheight=1)
    for t in leg.get_texts():
        t.set_color(th["ink"])
    fig.subplots_adjust(left=0.27, right=0.98, top=0.84, bottom=0.17)
    out = ROOT / "docs" / f"benchmark-{theme}.png"
    fig.savefig(out, facecolor=th["surface"])
    plt.close(fig)


if __name__ == "__main__":
    for t in THEMES:
        plot(t)
    print("wrote docs/benchmark-*.png")
