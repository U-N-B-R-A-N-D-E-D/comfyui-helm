"""Synthetic clips for the no-GPU pipeline test.

These frames are generated, not rendered. The report labels them SYNTHETIC. They exist to prove that the
manifest, scoring, criteria and contact sheet work end to end before a GPU is touched.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def write_synthetic_clip(directory: str | Path, amount: float, seed: int, frames: int = 8,
                         size: tuple[int, int] = (160, 96)) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    w, h = size
    for i in range(frames):
        t = i / max(1, frames - 1)
        frame = _frame(w, h, t, amount, seed, rng)
        Image.fromarray(frame, "RGB").save(directory / f"frame_{i:03d}.png", optimize=True)
    return directory


def _frame(w: int, h: int, t: float, amount: float, seed: int, rng: np.random.Generator) -> np.ndarray:
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = 0.18 + 0.30 * x + 0.05 * np.sin(6.0 * y + seed)
    base[..., 1] = 0.20 + 0.22 * y + 0.04 * np.cos(5.0 * x + seed)
    base[..., 2] = 0.28 + 0.18 * (1.0 - x) + 0.06 * amount
    base += rng.normal(0, 0.006, base.shape).astype(np.float32)
    image = Image.fromarray(np.clip(base * 255, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(image, "RGBA")
    speed = 0.25 + 0.55 * amount
    cx = int((0.12 + speed * t) * w)
    cy = int((0.52 + 0.08 * math.sin(4.0 * t + seed)) * h)
    radius = max(5, int(min(w, h) * (0.13 + 0.04 * amount)))
    d.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(235, 220, 190, 235))
    d.ellipse((cx - radius // 3, cy - radius // 3, cx + radius // 3, cy + radius // 3), fill=(50, 45, 40, 220))
    d.rectangle((int(w * 0.40), int(h * 0.30), int(w * 0.60), int(h * 0.70)),
                outline=(245, 245, 245, 160), width=2)
    if amount > 0:
        tint = int(60 * amount)
        d.rectangle((0, 0, w, h), outline=(tint, tint, tint, 0), width=1)
    return np.asarray(image, dtype=np.uint8)
