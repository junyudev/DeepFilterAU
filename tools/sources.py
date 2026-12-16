"""Pinned third-party inputs for model conversion and the demo, fetched on demand.

Every file is downloaded once into ~/.cache/deepfilterau and verified by SHA-256, so a
conversion or demo run is reproducible byte for byte.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

CACHE = Path.home() / ".cache" / "deepfilterau"
UPSTREAM = "https://github.com/Rikorose/DeepFilterNet/raw/7b14b895fe7fc42cab72b4a4c1e49c982bd6404b"

SOURCES = {
    # DeepFilterNet3 PyTorch checkpoint (MIT OR Apache-2.0)
    "DeepFilterNet3.zip": (
        f"{UPSTREAM}/models/DeepFilterNet3.zip",
        "49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2",
    ),
    # DeepFilterNet3 low-latency ONNX export (MIT OR Apache-2.0)
    "DeepFilterNet3_ll_onnx.tar.gz": (
        f"{UPSTREAM}/models/DeepFilterNet3_ll_onnx.tar.gz",
        "5998e58e8ba0e09bb76986ef97b84afa065a571ef282d4a1222f341e3251cf3a",
    ),
    # Demo speech: LibriVox "The Art of War", chapters 1-2 (public domain)
    "art_of_war_01-02.mp3": (
        "https://archive.org/download/art_of_war_librivox/art_of_war_01-02_sun_tzu.mp3",
        "1220dbd80c518bb5ee398ed5be9cb04f49df982704580beb91e6513e9549e132",
    ),
    # Demo noise: freesound.org #573577 "Short crisps eating noise" (CC0 1.0)
    "crisps_freesound_573577.wav": (
        f"{UPSTREAM}/assets/noise_freesound_573577.wav",
        "cb367b36e4e9d72d112377dd57bf354e13f0b30f8402c9e841ac47639e773497",
    ),
}


def fetch(name: str) -> Path:
    """Path to a verified local copy of SOURCES[name], downloading it if needed."""
    url, sha = SOURCES[name]
    path = CACHE / name
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, tmp)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if digest != sha:
            tmp.unlink()
            raise RuntimeError(f"{name}: checksum mismatch ({digest})")
        tmp.rename(path)
    return path
