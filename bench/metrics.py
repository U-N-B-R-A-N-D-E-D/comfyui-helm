"""Image and video metrics for the M0 benchmark.

No torch, no CLIP, no model downloads. These are the cheap, deterministic signals that can run on a CPU and that
answer the first question: did the steering change the clip, and did it keep the frame's structure and sound?

The semantic score (CLIP or a VLM judge) is deliberately optional and is not part of M0. If it is added later, it
must be recorded separately and must never be silently replaced by these proxies.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}


def load_frames(path: str | Path, max_side: int = 512, max_frames: int | None = None) -> list[np.ndarray]:
    """Load an image, an image sequence directory, or a video as float32 RGB frames in 0..1."""
    path = Path(path)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            raise ValueError(f"no image frames in {path}")
        if max_frames:
            files = files[:max_frames]
        return [_load_image(p, max_side) for p in files]
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        return [_load_image(path, max_side)]
    if path.suffix.lower() in VIDEO_EXTENSIONS:
        return _load_video(path, max_side, max_frames)
    raise ValueError(f"unsupported media: {path}")


def _load_image(path: Path, max_side: int) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im = _resize(im, max_side)
        return np.asarray(im, dtype=np.float32) / 255.0


def _resize(im: Image.Image, max_side: int) -> Image.Image:
    w, h = im.size
    if max(w, h) <= max_side:
        return im
    scale = max_side / max(w, h)
    return im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)


def _load_video(path: Path, max_side: int, max_frames: int | None) -> list[np.ndarray]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe are required to score video files")
    info = probe_media(path)
    w, h = info["width"], info["height"]
    cmd = [ffmpeg, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24"]
    if max_frames:
        cmd += ["-frames:v", str(max_frames)]
    cmd.append("-")
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    frame_bytes = w * h * 3
    if not raw or len(raw) % frame_bytes:
        raise ValueError(f"could not decode frames from {path}")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w, 3)
    frames = []
    for frame in arr:
        im = _resize(Image.fromarray(frame, "RGB"), max_side)
        frames.append(np.asarray(im, dtype=np.float32) / 255.0)
    return frames


def probe_media(path: str | Path) -> dict:
    """Return container facts without decoding frames. Missing audio is a fact, not an error."""
    path = Path(path)
    if path.is_dir() or path.suffix.lower() in IMAGE_EXTENSIONS:
        frames = load_frames(path)
        h, w = frames[0].shape[:2]
        return {"width": w, "height": h, "duration": None, "fps": None, "nb_frames": len(frames), "has_audio": False}
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {"width": None, "height": None, "duration": None, "fps": None, "nb_frames": None, "has_audio": None}
    cmd = [
        ffprobe, "-v", "error", "-show_entries",
        "stream=codec_type,width,height,avg_frame_rate,nb_frames:format=duration",
        "-of", "json", str(path),
    ]
    data = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout or "{}")
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = any(s.get("codec_type") == "audio" for s in streams)
    fps = None
    rate = video.get("avg_frame_rate")
    if rate and rate != "0/0":
        num, _, den = rate.partition("/")
        try:
            fps = float(num) / float(den or 1)
        except (ValueError, ZeroDivisionError):
            fps = None
    return {
        "width": video.get("width"),
        "height": video.get("height"),
        "duration": float(data.get("format", {}).get("duration")) if data.get("format", {}).get("duration") else None,
        "fps": fps,
        "nb_frames": int(video["nb_frames"]) if str(video.get("nb_frames", "")).isdigit() else None,
        "has_audio": audio,
    }


def summarize(frames: list[np.ndarray], baseline: list[np.ndarray] | None = None) -> dict:
    """Summarize a clip. With a baseline, add the structure and change metrics."""
    if not frames:
        raise ValueError("no frames")
    out = {
        "frames": len(frames),
        "luminance": _mean(_per_frame(frames, _luminance)),
        "saturation": _mean(_per_frame(frames, _saturation)),
        "edge_density": _mean(_per_frame(frames, _edge_density)),
        "motion": _motion(frames),
        "flicker": _flicker(frames),
        "seam_ratio": _seam_ratio(frames),
    }
    if baseline:
        n = min(len(frames), len(baseline))
        a, b = frames[:n], baseline[:n]
        out.update({
            "mean_abs_diff": _mean([float(np.mean(np.abs(x - y))) for x, y in zip(a, b)]),
            "ssim": _mean([_ssim(_gray(x), _gray(y)) for x, y in zip(a, b)]),
            "center_ssim": _mean([_ssim(_center(_gray(x)), _center(_gray(y))) for x, y in zip(a, b)]),
            "background_ssim": _mean([_border_ssim(_gray(x), _gray(y)) for x, y in zip(a, b)]),
            "lowfreq_ssim": _mean([_ssim(_downscale(_gray(x), 8), _downscale(_gray(y), 8)) for x, y in zip(a, b)]),
            "luminance_delta": out["luminance"] - _mean(_per_frame(baseline, _luminance)),
            "saturation_delta": out["saturation"] - _mean(_per_frame(baseline, _saturation)),
            "edge_density_delta": out["edge_density"] - _mean(_per_frame(baseline, _edge_density)),
        })
    return {k: _clean(v) for k, v in out.items()}


def score_path(path: str | Path, baseline: str | Path | None = None, max_frames: int | None = None) -> dict:
    frames = load_frames(path, max_frames=max_frames)
    base = load_frames(baseline, max_frames=max_frames) if baseline else None
    out = summarize(frames, base)
    out.update(probe_media(path))
    return out


def _clean(value):
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else None
    return value


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(np.mean(values)) if values else 0.0


def _per_frame(frames: list[np.ndarray], fn) -> list[float]:
    return [float(fn(f)) for f in frames]


def _gray(frame: np.ndarray) -> np.ndarray:
    return 0.2126 * frame[..., 0] + 0.7152 * frame[..., 1] + 0.0722 * frame[..., 2]


def _luminance(frame: np.ndarray) -> float:
    return float(np.mean(_gray(frame)))


def _saturation(frame: np.ndarray) -> float:
    mx = frame.max(axis=-1)
    mn = frame.min(axis=-1)
    return float(np.mean(np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)))


def _edge_density(frame: np.ndarray) -> float:
    g = _gray(frame)
    gy, gx = np.gradient(g)
    return float(np.mean(np.sqrt(gx * gx + gy * gy)))


def _motion(frames: list[np.ndarray]) -> float:
    if len(frames) < 2:
        return 0.0
    return _mean([float(np.mean(np.abs(frames[i] - frames[i - 1]))) for i in range(1, len(frames))])


def _flicker(frames: list[np.ndarray]) -> float:
    if len(frames) < 3:
        return 0.0
    lum = np.array([_luminance(f) for f in frames], dtype=np.float64)
    return float(np.mean(np.abs(np.diff(lum, n=2))))


def _seam_ratio(frames: list[np.ndarray]) -> float:
    if len(frames) < 3:
        return 0.0
    diffs = np.array([float(np.mean(np.abs(frames[i] - frames[i - 1]))) for i in range(1, len(frames))])
    median = float(np.median(diffs))
    return float(diffs.max() / median) if median > 1e-9 else 0.0


def _center(x: np.ndarray, fraction: float = 0.5) -> np.ndarray:
    h, w = x.shape
    ch, cw = max(1, int(h * fraction)), max(1, int(w * fraction))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return x[y0:y0 + ch, x0:x0 + cw]


def _border_ssim(x: np.ndarray, y: np.ndarray, fraction: float = 0.2) -> float:
    """SSIM over the four border strips, separately. A proxy for 'the frame stayed put'."""
    h, w = x.shape
    bh, bw = max(1, int(h * fraction)), max(1, int(w * fraction))
    strips = (
        (x[:bh, :], y[:bh, :]),
        (x[-bh:, :], y[-bh:, :]),
        (x[:, :bw], y[:, :bw]),
        (x[:, -bw:], y[:, -bw:]),
    )
    return _mean([_ssim(a, b) for a, b in strips])


def _downscale(x: np.ndarray, factor: int) -> np.ndarray:
    h, w = x.shape
    h, w = (h // factor) * factor, (w // factor) * factor
    if h == 0 or w == 0:
        return x
    return x[:h, :w].reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))


def _ssim(x: np.ndarray, y: np.ndarray, k: int = 7) -> float:
    """Local SSIM with a box window. Small, dependency-free, and good enough for a proxy."""
    x = x.astype(np.float64, copy=False)
    y = y.astype(np.float64, copy=False)
    if x.shape != y.shape:
        return 0.0
    if min(x.shape) < k:
        k = max(1, min(x.shape) - (1 - min(x.shape) % 2))
    if k < 3:
        return 1.0 if np.allclose(x, y) else 0.0
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x, mu_y = _box_mean(x, k), _box_mean(y, k)
    sigma_x = _box_mean(x * x, k) - mu_x * mu_x
    sigma_y = _box_mean(y * y, k) - mu_y * mu_y
    sigma_xy = _box_mean(x * y, k) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def _box_mean(x: np.ndarray, k: int) -> np.ndarray:
    pad = k // 2
    xp = np.pad(x, ((pad, pad), (pad, pad)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(xp, (k, k))
    return windows.mean(axis=(-1, -2))
