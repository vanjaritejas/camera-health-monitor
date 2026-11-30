"""Fast, interpretable image-quality features (about 5 ms per frame on one CPU core).

Each feature targets a physical symptom of a degraded camera:
  sharpness  -> blur, droplets, condensation
  dark channel / contrast -> fog and haze
  saturation / bright blobs -> glare
  noise / brightness -> low light
  thin bright residuals with one orientation -> rain streaks
  per-region statistics -> local problems such as dirt on part of the lens
"""
from __future__ import annotations

import numpy as np
import cv2

PROC_WIDTH = 320
GRID = (4, 4)  # rows, cols

FEATURE_NAMES = [
    # global photometry
    "mean", "std", "p05", "p50", "p95", "frac_saturated", "frac_dark", "entropy",
    # sharpness / detail
    "log_lap_var", "log_tenengrad", "edge_density", "edge_density_low", "hf_ratio",
    # haze
    "dark_channel_mean", "dark_channel_p90", "dark_channel_top_minus_bottom",
    "contrast_top", "contrast_bottom",
    # colour
    "saturation_mean", "colorfulness", "b_minus_r", "g_minus_mean",
    # noise
    "noise_sigma",
    # glare
    "max_blurred", "bright_blob_frac", "bright_peak_y", "ring_minus_mean",
    # directionality (motion blur, rain)
    "orient_entropy", "orient_max_frac", "log_gx_over_gy",
    "bright_residual_frac", "residual_orient_entropy",
    # regional (4x4 grid) order statistics
    "cell_sharp_min", "cell_sharp_p25", "cell_sharp_med", "cell_sharp_max", "cell_sharp_std",
    "cell_lowsharp_frac", "cell_contrast_min", "cell_contrast_med", "cell_contrast_std",
    "cell_flat_frac", "cell_bright_min", "cell_bright_max", "cell_bright_std",
]
N_FEATURES = len(FEATURE_NAMES)

_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
_KERNEL15 = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))


def prepare(img: np.ndarray) -> np.ndarray:
    """Resize to a fixed width (keeping aspect ratio) and make sure it is BGR uint8."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    h, w = img.shape[:2]
    if w != PROC_WIDTH:
        nh = max(32, int(round(h * PROC_WIDTH / w)))
        interp = cv2.INTER_AREA if w > PROC_WIDTH else cv2.INTER_LINEAR
        img = cv2.resize(img, (PROC_WIDTH, nh), interpolation=interp)
    return img


def _percentiles_u8(img8: np.ndarray, qs) -> list:
    """Percentiles of a uint8 image from its histogram (much faster than np.percentile)."""
    cdf = np.cumsum(np.bincount(img8.ravel(), minlength=256)).astype(np.float64)
    cdf /= cdf[-1]
    return [float(np.searchsorted(cdf, q / 100.0)) / 255.0 for q in qs]


def _entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _orientation_hist(gx: np.ndarray, gy: np.ndarray, bins: int = 8):
    mag, ang = cv2.cartToPolar(gx, gy)  # angle in [0, 2*pi)
    idx = (np.mod(ang, np.pi) * (bins / np.pi)).astype(np.int32).ravel()
    np.minimum(idx, bins - 1, out=idx)
    hist = np.bincount(idx, weights=mag.ravel(), minlength=bins)
    tot = hist.sum()
    if tot <= 1e-9:
        return np.full(bins, 1.0 / bins), 0.0
    return hist / tot, float(tot)


def extract(img: np.ndarray, return_maps: bool = False):
    """Return a float32 vector of ``N_FEATURES`` (and optional diagnostic maps)."""
    img = prepare(img)
    x = img.astype(np.float32) / 255.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape
    gray8 = (gray * 255).astype(np.uint8)
    f = {}

    # ---- global photometry
    p05, p50, p95 = _percentiles_u8(gray8, [5, 50, 95])
    f["mean"], f["std"] = float(gray.mean()), float(gray.std())
    f["p05"], f["p50"], f["p95"] = float(p05), float(p50), float(p95)
    f["frac_saturated"] = float((gray > 0.98).mean())
    f["frac_dark"] = float((gray < 0.04).mean())
    hist = np.bincount(gray8.ravel() // 4, minlength=64).astype(np.float64)
    f["entropy"] = _entropy(hist / hist.sum())

    # ---- sharpness / detail
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    f["log_lap_var"] = float(np.log(lap.var() + 1e-8))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    f["log_tenengrad"] = float(np.log((gx * gx + gy * gy).mean() + 1e-8))
    f["edge_density"] = float((cv2.Canny(gray8, 50, 150) > 0).mean())
    f["edge_density_low"] = float((cv2.Canny(gray8, 20, 60) > 0).mean())
    spec = np.abs(np.fft.rfft2(gray - gray.mean()))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    rad = np.sqrt(fx * fx + fy * fy)
    tot = spec.sum() + 1e-9
    f["hf_ratio"] = float(spec[rad > 0.125].sum() / tot)

    # ---- haze (dark channel prior)
    b8, g8, r8 = cv2.split(img)
    dark8 = cv2.erode(cv2.min(cv2.min(b8, g8), r8), _KERNEL15)
    dark = dark8.astype(np.float32) / 255.0
    f["dark_channel_mean"] = float(dark.mean())
    f["dark_channel_p90"] = _percentiles_u8(dark8, [90])[0]
    half = h // 2
    f["dark_channel_top_minus_bottom"] = float(dark[:half].mean() - dark[half:].mean())
    f["contrast_top"] = float(gray[:half].std())
    f["contrast_bottom"] = float(gray[half:].std())

    # ---- colour
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    f["saturation_mean"] = float(hsv[..., 1].mean() / 255.0)
    b, g, r = x[..., 0], x[..., 1], x[..., 2]
    rg, yb = r - g, 0.5 * (r + g) - b
    f["colorfulness"] = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
    f["b_minus_r"] = float(b.mean() - r.mean())
    f["g_minus_mean"] = float(g.mean() - x.mean())

    # ---- noise (Immerkaer 1996 fast estimator)
    conv = cv2.filter2D(gray, cv2.CV_32F, _IMMERKAER)
    f["noise_sigma"] = float(np.sqrt(np.pi / 2) * np.abs(conv[1:-1, 1:-1]).sum() / (6 * (w - 2) * (h - 2)))

    # ---- glare
    small = cv2.resize(gray, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), 2)  # ~sigma 8 at full resolution
    _, maxv, _, maxloc = cv2.minMaxLoc(blurred)
    sh_, sw_ = blurred.shape
    f["max_blurred"] = float(maxv)
    f["bright_blob_frac"] = float((blurred > 0.95).mean())
    f["bright_peak_y"] = float(maxloc[1] / sh_)
    yy, xx = np.ogrid[:sh_, :sw_]
    ring = (xx - maxloc[0]) ** 2 + (yy - maxloc[1]) ** 2 < (0.15 * np.hypot(sh_, sw_)) ** 2
    f["ring_minus_mean"] = float(small[ring].mean() - small.mean())

    # ---- directionality
    p_orient, _ = _orientation_hist(gx, gy)
    f["orient_entropy"] = _entropy(p_orient) / 3.0  # normalised by log2(8)
    f["orient_max_frac"] = float(p_orient.max())
    f["log_gx_over_gy"] = float(np.log((gx * gx).mean() + 1e-8) - np.log((gy * gy).mean() + 1e-8))
    residual = gray - cv2.medianBlur(gray8, 5).astype(np.float32) / 255.0
    thin_bright = residual > 0.03
    f["bright_residual_frac"] = float(thin_bright.mean())
    rx = cv2.Sobel(residual, cv2.CV_32F, 1, 0, ksize=3)
    ry = cv2.Sobel(residual, cv2.CV_32F, 0, 1, ksize=3)
    p_res, _ = _orientation_hist(rx, ry)
    f["residual_orient_entropy"] = _entropy(p_res) / 3.0

    # ---- regional statistics
    rows, cols = GRID
    sharp = np.empty((rows, cols), np.float32)
    contrast = np.empty((rows, cols), np.float32)
    bright = np.empty((rows, cols), np.float32)
    ys = np.linspace(0, h, rows + 1).astype(int)
    xs = np.linspace(0, w, cols + 1).astype(int)
    for i in range(rows):
        for j in range(cols):
            cell_lap = lap[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            cell = gray[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            sharp[i, j] = np.log(cell_lap.var() + 1e-8)
            contrast[i, j] = cell.std()
            bright[i, j] = cell.mean()
    sv = sharp.ravel()
    med = float(np.median(sv))
    f["cell_sharp_min"] = float(sv.min())
    f["cell_sharp_p25"] = float(np.percentile(sv, 25))
    f["cell_sharp_med"] = med
    f["cell_sharp_max"] = float(sv.max())
    f["cell_sharp_std"] = float(sv.std())
    f["cell_lowsharp_frac"] = float((sv < med - 2.0).mean())
    cv_ = contrast.ravel()
    f["cell_contrast_min"] = float(cv_.min())
    f["cell_contrast_med"] = float(np.median(cv_))
    f["cell_contrast_std"] = float(cv_.std())
    f["cell_flat_frac"] = float((cv_ < 0.02).mean())
    bv = bright.ravel()
    f["cell_bright_min"], f["cell_bright_max"], f["cell_bright_std"] = float(bv.min()), float(bv.max()), float(bv.std())

    vec = np.array([f[k] for k in FEATURE_NAMES], np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    if return_maps:
        return vec, {"cell_sharpness": sharp, "cell_contrast": contrast, "cell_brightness": bright, "dark_channel": dark}
    return vec


def extract_dict(img: np.ndarray) -> dict:
    return dict(zip(FEATURE_NAMES, extract(img).tolist()))
