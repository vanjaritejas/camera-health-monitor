"""Synthetic video clips where a degradation builds up over time.

Each clip: ``n_clean`` healthy frames, a ``n_ramp`` ramp from 0 to max severity,
then ``n_hold`` frames at max severity. The camera slowly zooms in (like driving
forward) with small jitter, and the degradation layout is fixed for the clip, so
dirt grows and fog thickens smoothly instead of flickering.

This is what lets us measure *alert latency*: how degraded the view already was
when the monitor first warned.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, List

import cv2
import numpy as np

from .degradations import apply_degradation, scene_jitter, sensor_jitter


@dataclass
class Clip:
    cause: str
    severity: np.ndarray                     # true severity per frame
    frames: List[np.ndarray] = field(default_factory=list)
    clean: List[np.ndarray] = field(default_factory=list)


def _view(base, t, total, rng_motion, cx, cy, out_w):
    h, w = base.shape[:2]
    aspect = 4 / 3
    cw0 = min(w, int(h * aspect))
    scale = 1.0 - 0.2 * t / max(1, total - 1)
    cw, ch = int(cw0 * scale), int(cw0 * scale / aspect)
    jx, jy = rng_motion.normal(0, 1.2, 2)
    x0 = int(np.clip(cx - cw / 2 + jx, 0, w - cw))
    y0 = int(np.clip(cy - ch / 2 + jy, 0, h - ch))
    crop = base[y0:y0 + ch, x0:x0 + cw]
    return cv2.resize(crop, (out_w, int(round(out_w / aspect))), interpolation=cv2.INTER_AREA)


def iter_clip(base: np.ndarray, cause: str, seed: int, n_clean: int = 30, n_ramp: int = 90,
              n_hold: int = 30, max_severity: float = 1.0, out_w: int = 320) -> Iterator[tuple]:
    """Yield (degraded_frame, clean_frame, true_severity) one frame at a time."""
    rng = np.random.default_rng(seed)
    total = n_clean + n_ramp + n_hold
    if cause == "clear":
        sev = np.zeros(total)
    else:
        sev = np.concatenate([np.zeros(n_clean), np.linspace(0, max_severity, n_ramp), np.full(n_hold, max_severity)])
    h, w = base.shape[:2]
    cx, cy = w * rng.uniform(0.45, 0.55), h * rng.uniform(0.45, 0.55)
    jitter_seed = int(rng.integers(1 << 31))
    layout_seed = int(rng.integers(1 << 31))
    drift = rng.uniform(-0.08, 0.08)  # slow lighting change, should NOT trigger alerts
    motion = np.random.default_rng(seed + 1)
    for t in range(total):
        clean = _view(base, t, total, motion, cx, cy, out_w)
        clean = scene_jitter(clean, np.random.default_rng(jitter_seed), strength=0.6)
        if drift:
            k = 1.0 + drift * t / max(1, total - 1)
            clean = np.clip(clean.astype(np.float32) * k, 0, 255).astype(np.uint8)
        degraded = apply_degradation(clean, cause, float(sev[t]), seed=layout_seed, t=t)
        degraded = sensor_jitter(degraded, np.random.default_rng([seed, t]))
        yield degraded, clean, float(sev[t])


def make_clip(base: np.ndarray, cause: str, seed: int, keep_clean: bool = False, **kw) -> Clip:
    clip = Clip(cause=cause, severity=np.zeros(0))
    sev = []
    for deg, clean, s in iter_clip(base, cause, seed, **kw):
        clip.frames.append(deg)
        if keep_clean:
            clip.clean.append(clean)
        sev.append(s)
    clip.severity = np.array(sev)
    return clip
