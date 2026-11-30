"""Physically-motivated synthetic camera degradations.

Every function takes a BGR uint8 image and a severity in [0, 1] and returns a
degraded BGR uint8 image of the same shape.

Two random generators are used:
  * ``layout`` decides *where* things are (sun position, dirt mask, droplets).
    Re-using the same seed across frames keeps the layout stable, so a video
    can show dirt slowly growing instead of flickering randomly.
  * ``dyn`` decides things that change every frame (falling rain, sensor noise).
"""
from __future__ import annotations

import numpy as np
import cv2

CAUSES = ("clear", "fog", "glare", "rain", "soiling", "low_light", "blur")
DEGRADATIONS = CAUSES[1:]
CAUSE_TO_IDX = {c: i for i, c in enumerate(CAUSES)}


# --------------------------------------------------------------------------- utils
def _f(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


REF_WIDTH = 320.0  # all pixel sizes below are defined at this width and scaled to the input


def _k(img: np.ndarray) -> float:
    """Resolution scale: a 50% blur must look the same on a 320 px or a 1920 px frame."""
    return img.shape[1] / REF_WIDTH


def smooth_noise(rng: np.random.Generator, h: int, w: int, scale: float) -> np.ndarray:
    """Low-frequency noise field in [0, 1]; ``scale`` is the blob size in pixels."""
    sh, sw = max(2, int(h / scale)), max(2, int(w / scale))
    n = rng.random((sh, sw)).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    n = cv2.GaussianBlur(n, (0, 0), sigmaX=max(1.0, scale / 3.0))
    n -= n.min()
    n /= n.max() + 1e-6
    return n


# --------------------------------------------------------------------------- fog
def add_fog(img, s, layout, dyn):
    """Atmospheric scattering model: I = J * t + A * (1 - t), t = exp(-beta * depth)."""
    x = _f(img)
    h, w = x.shape[:2]
    k = _k(img)
    horizon = layout.uniform(0.35, 0.6)
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    depth = np.where(y < horizon, 1.0, 1.0 - 0.85 * (y - horizon) / (1.0 - horizon + 1e-6))
    depth = np.broadcast_to(depth, (h, w)).astype(np.float32)
    depth = depth * (0.85 + 0.3 * smooth_noise(layout, h, w, 40 * k))  # patchy fog
    beta = 0.2 + 2.6 * s
    t = np.exp(-beta * (0.25 + 0.75 * depth))[..., None]
    a = layout.uniform(0.72, 0.95)
    airlight = np.array([a + layout.uniform(0, 0.04), a, a - layout.uniform(0, 0.03)], np.float32)
    out = x * t + airlight * (1 - t)
    if s > 0.3:
        out = cv2.GaussianBlur(out, (0, 0), (0.5 + 1.5 * s) * k)
    return _u8(out)


# --------------------------------------------------------------------------- glare
def add_glare(img, s, layout, dyn):
    """Sun glare: saturated core, halo, veiling glare, streaks and lens ghosts."""
    x = _f(img)
    h, w = x.shape[:2]
    k = _k(img)
    thick = max(1, int(round(k)))
    cx, cy = layout.uniform(0.1, 0.9) * w, layout.uniform(0.02, 0.55) * h
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    diag = float(np.hypot(h, w))
    r = np.hypot(xx - cx, yy - cy) / diag

    core = np.exp(-((r / (0.025 + 0.06 * s)) ** 2))
    halo = np.exp(-r / (0.06 + 0.22 * s)) * (0.35 + 0.65 * s)
    veil = (0.05 + 0.35 * s) * np.exp(-r / 0.6)
    light = core + halo + veil

    streak = np.zeros((h, w), np.float32)
    for _ in range(int(layout.integers(4, 10))):
        ang = layout.uniform(0, np.pi)
        length = diag * layout.uniform(0.2, 0.6) * (0.4 + s)
        dx, dy = np.cos(ang) * length, np.sin(ang) * length
        cv2.line(streak, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)),
                 float(layout.uniform(0.3, 0.8)), thick, cv2.LINE_AA)
    streak = cv2.GaussianBlur(streak, (0, 0), 1.5 * k) * (0.3 + 0.7 * s) * np.exp(-r / 0.3)
    light = light + streak

    ghosts = np.zeros((h, w, 3), np.float32)
    vx, vy = w / 2 - cx, h / 2 - cy
    for _ in range(int(layout.integers(2, 5))):
        f = layout.uniform(0.5, 1.8)
        rad = max(2, int(diag * layout.uniform(0.015, 0.05)))
        col = tuple(float(c) for c in layout.uniform(0.2, 0.6, 3))
        cv2.circle(ghosts, (int(cx + vx * f), int(cy + vy * f)), rad, col, -1, cv2.LINE_AA)
    ghosts = cv2.GaussianBlur(ghosts, (0, 0), 3 * k) * (0.15 + 0.35 * s)

    warm_white = np.array([0.85, 0.95, 1.0], np.float32)  # BGR
    light_rgb = np.clip(light[..., None] * warm_white + ghosts, 0, 1)
    out = 1 - (1 - x) * (1 - light_rgb)  # screen blend
    return _u8(out)


# --------------------------------------------------------------------------- rain
def add_rain(img, s, layout, dyn):
    """Falling streaks (change every frame) plus droplets stuck on the lens."""
    x = _f(img)
    h, w = x.shape[:2]
    k = _k(img)
    area = (h * w) / (320 * 240) / (k * k)  # frame area relative to a 320x240 frame
    thick = max(1, int(round(k)))
    tilt = np.deg2rad(layout.normal(0, 12))
    ux, uy = np.sin(tilt), np.cos(tilt)

    n = max(1, int((150 + 1800 * s) * area))
    xs, ys = dyn.uniform(0, w, n), dyn.uniform(-20 * k, h, n)
    lens = dyn.uniform(6, 20, n) * k
    p0 = np.stack([xs, ys], 1)
    p1 = np.stack([xs + ux * lens, ys + uy * lens], 1)
    pts = np.round(np.stack([p0, p1], 1)).astype(np.int32)
    streaks = np.zeros((h, w), np.float32)
    cv2.polylines(streaks, list(pts), False, 1.0, thick, cv2.LINE_AA)
    streaks = cv2.GaussianBlur(streaks, (0, 0), 0.7 * k) * dyn.uniform(0.6, 0.9)

    out = x * (1 - 0.18 * s)  # overcast
    m = out.mean()
    out = m + (out - m) * (1 - 0.25 * s)
    alpha = 0.12 + 0.3 * s
    out = 1 - (1 - out) * (1 - alpha * streaks[..., None])

    blurred = cv2.GaussianBlur(out, (0, 0), 6 * k)
    mask = np.zeros((h, w), np.float32)
    for _ in range(int((2 + 22 * s) * np.sqrt(area))):  # drawn last: layout stays stable
        cx, cy = layout.uniform(0, w), layout.uniform(0, h)
        rx = layout.uniform(4, 16) * k * (0.6 + 0.6 * s)
        ry = rx * layout.uniform(0.7, 1.3)
        cv2.ellipse(mask, (int(cx), int(cy)), (max(2, int(rx)), max(2, int(ry))),
                    float(layout.uniform(0, 180)), 0, 360, 1.0, -1, cv2.LINE_AA)
    mask = cv2.GaussianBlur(mask, (0, 0), 2.0 * k)[..., None]
    out = out * (1 - mask) + np.clip(blurred * 1.08 + 0.03, 0, 1) * mask
    if s > 0.2:
        out = cv2.GaussianBlur(out, (0, 0), (0.3 + 0.8 * s) * k)
    return _u8(out)


# --------------------------------------------------------------------------- soiling
def add_soiling(img, s, layout, dyn):
    """Mud / dirt on the lens: opaque blobs with out-of-focus edges."""
    x = _f(img)
    h, w = x.shape[:2]
    k = _k(img)
    noise = 0.85 * smooth_noise(layout, h, w, layout.uniform(30, 70) * k) + 0.15 * smooth_noise(layout, h, w, 18 * k)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    edge = np.maximum(np.abs(xx / w - 0.5), np.abs(yy / h - 0.5)) * 2  # dirt collects at edges
    field = noise + (0.25 * edge + 0.15 * (yy / h)) * layout.uniform(0.5, 1.5)
    coverage = 0.04 + 0.5 * s
    hard = (field >= np.quantile(field, 1 - coverage)).astype(np.float32)
    soft = cv2.GaussianBlur(hard, (0, 0), (3 + 4 * layout.random()) * k)
    opacity = layout.uniform(0.75, 1.0) * (0.7 + 0.3 * smooth_noise(layout, h, w, 40 * k))  # some smears are translucent
    base_col = np.array([layout.uniform(25, 60), layout.uniform(35, 75), layout.uniform(50, 100)], np.float32) / 255
    texture = smooth_noise(layout, h, w, 14 * k)[..., None] * 0.08 - 0.04
    dirt = np.clip(base_col + texture, 0, 1)

    halo = np.clip(cv2.GaussianBlur(hard, (0, 0), 8 * k) * 1.5, 0, 1)[..., None]
    out = x * (1 - halo) + cv2.GaussianBlur(x, (0, 0), 3 * k) * halo
    m = (soft * opacity)[..., None]
    out = out * (1 - m) + dirt * m
    return _u8(out)


# --------------------------------------------------------------------------- low light
def add_low_light(img, s, layout, dyn):
    """Under-exposure with gamma, street-light colour cast and signal-dependent noise."""
    x = _f(img)
    out = (x ** (1.0 + 1.3 * s)) * (1.0 - 0.8 * s)
    if layout.random() < 0.5:
        cast = np.array([0.85, 0.95, 1.08], np.float32)  # sodium lamps (warm)
    else:
        cast = np.array([1.08, 1.0, 0.9], np.float32)   # LED / moonlight (cool)
    out = out * (1 - 0.5 * s + 0.5 * s * cast)
    a = 0.0003 + 0.012 * s ** 1.5
    b = (0.002 + 0.01 * s) ** 2
    noise = dyn.standard_normal(out.shape).astype(np.float32) * np.sqrt(a * out + b)
    out = out + noise
    if layout.random() < 0.5:  # camera auto-gain brightens but amplifies noise
        out = out * (1.0 + 1.5 * s)
    return _u8(np.clip(out, 0, 1))


# --------------------------------------------------------------------------- blur
def add_blur(img, s, layout, dyn):
    """Defocus, motion or Gaussian blur (e.g. condensation, vibration, focus failure)."""
    x = _f(img)
    k_res = _k(img)
    kind = layout.choice(["defocus", "motion", "gaussian"])
    if kind == "gaussian":
        return _u8(cv2.GaussianBlur(x, (0, 0), (0.6 + 4.0 * s) * k_res))
    if kind == "defocus":
        r = (1.0 + 8.0 * s) * k_res
        k = int(2 * np.ceil(r) + 1)
        kern = np.zeros((k, k), np.float32)
        cv2.circle(kern, (k // 2, k // 2), int(round(r)), 1.0, -1, cv2.LINE_AA)
    else:
        length = (3 + 24 * s) * k_res
        k = int(np.ceil(length)) | 1
        kern = np.zeros((k, k), np.float32)
        ang = np.deg2rad(layout.uniform(0, 180))
        c = k // 2
        dx, dy = np.cos(ang) * length / 2, np.sin(ang) * length / 2
        cv2.line(kern, (int(round(c - dx)), int(round(c - dy))),
                 (int(round(c + dx)), int(round(c + dy))), 1.0, 1, cv2.LINE_AA)
    kern /= kern.sum()
    return _u8(cv2.filter2D(x, -1, kern, borderType=cv2.BORDER_REFLECT))


_FUNCS = {
    "fog": add_fog,
    "glare": add_glare,
    "rain": add_rain,
    "soiling": add_soiling,
    "low_light": add_low_light,
    "blur": add_blur,
}


# --------------------------------------------------------------------------- public API
def apply_degradation(img: np.ndarray, cause: str, severity: float, seed: int = 0, t: int = 0) -> np.ndarray:
    """Apply one degradation. Same ``seed`` + different ``t`` = same layout, new frame."""
    img = _ensure_bgr(img)
    if cause not in CAUSE_TO_IDX:
        raise ValueError(f"unknown cause {cause!r}; expected one of {CAUSES}")
    if cause == "clear" or severity <= 0:
        return img.copy()
    layout = np.random.default_rng(seed)
    dyn = np.random.default_rng([seed, t])
    return _FUNCS[cause](img, float(np.clip(severity, 0.0, 1.0)), layout, dyn)


def scene_jitter(img: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Normal photometric variation of a *healthy* scene (before optics)."""
    x = _f(_ensure_bgr(img))
    b = rng.uniform(-0.08, 0.08) * strength
    c = 1 + rng.uniform(-0.15, 0.15) * strength
    g = 1 + rng.uniform(-0.15, 0.15) * strength
    x = np.clip((x - 0.5) * c + 0.5 + b, 0, 1) ** g
    gray = x.mean(axis=2, keepdims=True)
    x = gray + (x - gray) * (1 + rng.uniform(-0.2, 0.2) * strength)
    return _u8(np.clip(x, 0, 1))


def sensor_jitter(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mild read noise and JPEG compression (after optics)."""
    x = _f(img)
    x = x + rng.standard_normal(x.shape).astype(np.float32) * rng.uniform(0, 0.008)
    out = _u8(np.clip(x, 0, 1))
    if rng.random() < 0.5:
        q = int(rng.integers(55, 96))
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


def make_sample(img: np.ndarray, cause: str, severity: float, seed: int) -> np.ndarray:
    """Full synthesis chain: scene jitter -> degradation -> sensor jitter."""
    rng = np.random.default_rng([seed, 7919])
    x = scene_jitter(img, rng)
    x = apply_degradation(x, cause, severity, seed=seed)
    return sensor_jitter(x, rng)
