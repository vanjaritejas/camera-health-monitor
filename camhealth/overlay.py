"""Draw the camera-health readout onto a video frame (OpenCV only)."""
from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

# BGR
COLORS = {"OK": (94, 168, 46), "DEGRADED": (20, 160, 245), "CRITICAL": (52, 52, 220)}
INK = (245, 245, 245)
MUTED = (175, 175, 175)
PANEL = (28, 30, 34)

CAUSE_TEXT = {
    "clear": "view clear",
    "fog": "fog / haze",
    "glare": "sun glare",
    "rain": "rain on lens",
    "soiling": "dirt on lens",
    "low_light": "too dark",
    "blur": "blurred image",
}


def _panel(img, x0, y0, x1, y1, alpha=0.72):
    roi = img[y0:y1, x0:x1]
    overlay = np.full_like(roi, PANEL)
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, dst=roi)


def draw_hud(frame: np.ndarray, state, history: Optional[Sequence[float]] = None,
             fps: Optional[float] = None, thresholds=(70.0, 40.0)) -> np.ndarray:
    img = frame.copy()
    h, w = img.shape[:2]
    k = max(0.5, w / 640.0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    color = COLORS.get(state.status, INK)

    # status panel (top-left)
    pw, ph = int(250 * k), int(92 * k)
    x0, y0 = int(10 * k), int(10 * k)
    _panel(img, x0, y0, min(w, x0 + pw), min(h, y0 + ph))
    cv2.rectangle(img, (x0, y0), (x0 + int(6 * k), y0 + ph), color, -1)
    cv2.putText(img, state.status, (x0 + int(16 * k), y0 + int(28 * k)), font, 0.75 * k, color, max(1, int(2 * k)), cv2.LINE_AA)
    cv2.putText(img, f"{state.health:5.1f}", (x0 + pw - int(96 * k), y0 + int(30 * k)), font, 0.8 * k, INK, max(1, int(2 * k)), cv2.LINE_AA)
    cv2.putText(img, "health", (x0 + pw - int(96 * k), y0 + int(46 * k)), font, 0.4 * k, MUTED, 1, cv2.LINE_AA)

    bx0, bx1 = x0 + int(16 * k), x0 + pw - int(14 * k)
    by = y0 + int(56 * k)
    cv2.rectangle(img, (bx0, by), (bx1, by + int(8 * k)), (70, 70, 70), -1)
    fill = bx0 + int((bx1 - bx0) * np.clip(state.health / 100.0, 0, 1))
    cv2.rectangle(img, (bx0, by), (fill, by + int(8 * k)), color, -1)
    for t in thresholds:
        tx = bx0 + int((bx1 - bx0) * t / 100.0)
        cv2.line(img, (tx, by - int(3 * k)), (tx, by + int(11 * k)), INK, 1)

    label = CAUSE_TEXT.get(state.cause, state.cause)
    sub = label if state.status == "OK" else f"cause: {label}"
    cv2.putText(img, sub, (x0 + int(16 * k), y0 + int(84 * k)), font, 0.5 * k, INK, 1, cv2.LINE_AA)
    if fps:
        cv2.putText(img, f"{fps:.0f} fps", (x0 + pw - int(70 * k), y0 + int(84 * k)), font, 0.4 * k, MUTED, 1, cv2.LINE_AA)

    # sparkline (bottom-right)
    if history is not None and len(history) > 1:
        sw, sh = int(220 * k), int(60 * k)
        sx0, sy0 = w - sw - int(10 * k), h - sh - int(10 * k)
        _panel(img, sx0, sy0, sx0 + sw, sy0 + sh)
        hist = np.asarray(history[-150:], np.float32)
        xs = np.linspace(sx0 + 4, sx0 + sw - 4, len(hist))
        ys = sy0 + sh - 4 - (sh - 8) * np.clip(hist, 0, 100) / 100.0
        for t in thresholds:
            ty = int(sy0 + sh - 4 - (sh - 8) * t / 100.0)
            cv2.line(img, (sx0 + 4, ty), (sx0 + sw - 4, ty), (90, 90, 90), 1)
        pts = np.stack([xs, ys], 1).astype(np.int32)
        cv2.polylines(img, [pts], False, color, max(1, int(2 * k)), cv2.LINE_AA)

    if state.status == "CRITICAL":
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, max(3, int(6 * k)))
    return img
