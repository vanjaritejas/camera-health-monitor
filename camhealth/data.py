"""Base images, synthetic sample generation and feature-set building.

Base images should be *clean* (clear weather, daytime, clean lens). Degradations
are added synthetically so every sample has an exact cause and severity label.
"""
from __future__ import annotations

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np

from .degradations import CAUSES, CAUSE_TO_IDX, make_sample
from .features import N_FEATURES, extract

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# --------------------------------------------------------------------------- loading
def list_images(root: str | os.PathLike) -> List[Path]:
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS)


def load_bgr(path: str | os.PathLike, max_side: int = 960) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"could not read image {path}")
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        k = max_side / max(h, w)
        img = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    return img


def load_folder(root: str | os.PathLike, limit: int | None = None, max_side: int = 960) -> List[np.ndarray]:
    paths = list_images(root)
    if limit:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError(f"no images found under {root}")
    return [load_bgr(p, max_side) for p in paths]


def skimage_photos() -> List[np.ndarray]:
    """A handful of natural photos bundled with scikit-image (no download needed)."""
    import skimage.data as d

    out = []
    for name in ["astronaut", "coffee", "chelsea", "rocket", "camera", "clock", "coins", "grass", "gravel", "brick"]:
        try:
            im = getattr(d, name)()
        except Exception:
            continue
        im = np.asarray(im)
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else cv2.cvtColor(im[..., :3], cv2.COLOR_RGB2BGR)
        out.append(im)
    try:
        left, right, _ = d.stereo_motorcycle()
        out += [cv2.cvtColor(left, cv2.COLOR_RGB2BGR), cv2.cvtColor(right, cv2.COLOR_RGB2BGR)]
    except Exception:
        pass
    return out


# --------------------------------------------------------------------------- procedural scenes
def procedural_scene(rng: np.random.Generator, w: int = 480, h: int = 360) -> np.ndarray:
    """A synthetic daytime street scene. Used for offline demos and tests only;
    train on real clean driving images (e.g. BDD100K clear/daytime) for real use."""
    img = np.zeros((h, w, 3), np.uint8)
    horizon = int(h * rng.uniform(0.35, 0.55))

    top = rng.uniform([170, 110, 60], [255, 190, 140])
    bot = rng.uniform([200, 190, 170], [255, 240, 230])
    t = np.linspace(0, 1, horizon)[:, None, None]
    img[:horizon] = np.clip(top * (1 - t) + bot * t, 0, 255).astype(np.uint8)
    for _ in range(int(rng.integers(0, 6))):  # clouds
        c = (int(rng.uniform(0, w)), int(rng.uniform(0, horizon * 0.7)))
        ax = (int(rng.uniform(20, 70)), int(rng.uniform(6, 18)))
        cv2.ellipse(img, c, ax, 0, 0, 360, tuple(int(v) for v in rng.uniform(225, 250, 3)), -1, cv2.LINE_AA)

    ground = rng.uniform([50, 90, 50], [110, 160, 120])
    gnoise = rng.normal(0, 12, (h - horizon, w, 1))
    img[horizon:] = np.clip(ground + gnoise, 0, 255).astype(np.uint8)

    vp_x = w * rng.uniform(0.35, 0.65)
    half = w * rng.uniform(0.45, 0.9)
    road = np.array([[vp_x - 3, horizon], [vp_x + 3, horizon], [w / 2 + half, h], [w / 2 - half, h]], np.int32)
    asphalt = rng.uniform(70, 125)
    cv2.fillPoly(img, [road], (int(asphalt), int(asphalt), int(asphalt + rng.uniform(-5, 5))), cv2.LINE_AA)
    road_mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(road_mask, [road], 255)
    grain = rng.normal(0, 7, (h, w, 1))
    img = np.where(road_mask[..., None] > 0, np.clip(img + grain, 0, 255), img).astype(np.uint8)

    for frac in (-0.33, 0.0, 0.33):  # dashed lane lines
        bx = w / 2 + frac * 2 * half
        for k in range(12):
            a, b = k / 12, (k + 0.5) / 12
            p1 = (int(vp_x + (bx - vp_x) * a ** 1.6), int(horizon + (h - horizon) * a ** 1.6))
            p2 = (int(vp_x + (bx - vp_x) * b ** 1.6), int(horizon + (h - horizon) * b ** 1.6))
            cv2.line(img, p1, p2, (235, 235, 235), max(1, int(4 * b)), cv2.LINE_AA)

    for side in (-1, 1):  # buildings
        x = vp_x + side * rng.uniform(15, 40)
        for _ in range(int(rng.integers(3, 8))):
            bw, bh = rng.uniform(25, 80), rng.uniform(30, horizon * 0.9)
            x0 = int(x if side > 0 else x - bw)
            col = tuple(int(v) for v in rng.uniform(60, 210, 3))
            cv2.rectangle(img, (x0, int(horizon - bh)), (int(x0 + bw), horizon), col, -1)
            for wy in range(int(horizon - bh + 6), horizon - 6, 10):
                for wx in range(x0 + 4, int(x0 + bw) - 5, 9):
                    cv2.rectangle(img, (wx, wy), (wx + 4, wy + 5), tuple(int(v * 0.45) for v in col), -1)
            x += side * (bw + rng.uniform(2, 10))

    for _ in range(int(rng.integers(2, 9))):  # trees
        tx = int(rng.uniform(0, w))
        ty = int(horizon + rng.uniform(0, (h - horizon) * 0.3))
        rad = int(rng.uniform(10, 35))
        cv2.line(img, (tx, ty), (tx, ty - rad), (40, 60, 80), max(2, rad // 6))
        cv2.circle(img, (tx, ty - rad), rad, tuple(int(v) for v in rng.uniform([30, 90, 30], [80, 160, 80])), -1, cv2.LINE_AA)

    for _ in range(int(rng.integers(1, 6))):  # cars
        a = rng.uniform(0.15, 0.95)
        cy = int(horizon + (h - horizon) * a)
        cx = int(vp_x + (w / 2 + rng.uniform(-0.5, 0.5) * half - vp_x) * a)
        cw, ch = int(10 + 120 * a), int(7 + 70 * a)
        col = tuple(int(v) for v in rng.uniform(20, 230, 3))
        cv2.rectangle(img, (cx - cw // 2, cy - ch), (cx + cw // 2, cy), col, -1)
        cv2.rectangle(img, (cx - cw // 3, cy - ch), (cx + cw // 3, cy - ch // 2), (40, 30, 30), -1)
        cv2.rectangle(img, (cx - cw // 2 + 2, cy - ch // 3), (cx - cw // 2 + cw // 6, cy - ch // 5), (40, 40, 220), -1)
        cv2.rectangle(img, (cx + cw // 2 - cw // 6, cy - ch // 3), (cx + cw // 2 - 2, cy - ch // 5), (40, 40, 220), -1)

    for _ in range(int(rng.integers(0, 4))):  # poles and signs
        px = int(rng.uniform(0, w))
        cv2.line(img, (px, int(horizon * rng.uniform(0.3, 0.8))), (px, int(horizon + rng.uniform(10, 60))), (90, 90, 90), 2)

    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    return img


def procedural_scenes(n: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [procedural_scene(rng) for _ in range(n)]


# --------------------------------------------------------------------------- views & samples
def random_view(img: np.ndarray, rng: np.random.Generator, out_w: int = 320) -> np.ndarray:
    """Random 4:3 or 16:9 crop, resized to ``out_w`` wide, optionally flipped."""
    aspect = 4 / 3 if rng.random() < 0.6 else 16 / 9
    h, w = img.shape[:2]
    cw = min(w, int(h * aspect))
    ch = int(cw / aspect)
    scale = rng.uniform(0.6, 1.0)
    cw, ch = max(16, int(cw * scale)), max(12, int(ch * scale))
    x0 = int(rng.integers(0, w - cw + 1))
    y0 = int(rng.integers(0, h - ch + 1))
    crop = img[y0:y0 + ch, x0:x0 + cw]
    out_h = int(round(out_w / aspect))
    crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA if cw > out_w else cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        crop = crop[:, ::-1].copy()
    return crop


def sample_spec(n: int, seed: int, severity_range=(0.15, 1.0), causes: Sequence[str] = CAUSES):
    """Deterministic list of (cause, severity, seed) with balanced classes."""
    rng = np.random.default_rng(seed)
    cause_list = [causes[i % len(causes)] for i in range(n)]
    rng.shuffle(cause_list)
    specs = []
    for i, c in enumerate(cause_list):
        sev = 0.0 if c == "clear" else float(rng.uniform(*severity_range))
        specs.append((c, sev, int(seed * 1_000_003 + i)))
    return specs


def render_sample(bases: Sequence[np.ndarray], cause: str, severity: float, seed: int, out_w: int = 320) -> np.ndarray:
    rng = np.random.default_rng([seed, 31])
    base = bases[int(rng.integers(0, len(bases)))]
    view = random_view(base, rng, out_w)
    return make_sample(view, cause, severity, seed)


_WORKER_BASES: Sequence[np.ndarray] = ()


def _init_worker(bases):
    global _WORKER_BASES
    _WORKER_BASES = bases


def _feature_job(spec_chunk):
    out = []
    for cause, sev, seed in spec_chunk:
        img = render_sample(_WORKER_BASES, cause, sev, seed)
        out.append(extract(img))
    return out


def build_feature_set(bases: Sequence[np.ndarray], n: int, seed: int, workers: int = 1,
                      severity_range=(0.15, 1.0), progress: bool = True):
    """Render ``n`` synthetic samples and return X, y_cause (int), y_severity (float)."""
    specs = sample_spec(n, seed, severity_range)
    chunks = [specs[i:i + 256] for i in range(0, len(specs), 256)]
    feats: List[np.ndarray] = []
    if workers <= 1:
        _init_worker(bases)
        for k, ch in enumerate(chunks):
            feats += _feature_job(ch)
            if progress:
                print(f"\r  features {min((k + 1) * 256, n)}/{n}", end="", flush=True)
    else:
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(bases,)) as ex:
            for k, res in enumerate(ex.map(_feature_job, chunks)):
                feats += res
                if progress:
                    print(f"\r  features {min((k + 1) * 256, n)}/{n}", end="", flush=True)
    if progress:
        print()
    X = np.stack(feats).astype(np.float32) if feats else np.zeros((0, N_FEATURES), np.float32)
    y_cause = np.array([CAUSE_TO_IDX[c] for c, _, _ in specs], np.int64)
    y_sev = np.array([s for _, s, _ in specs], np.float32)
    return X, y_cause, y_sev


def split_bases(bases: Sequence[np.ndarray], val_frac: float, seed: int) -> Tuple[list, list]:
    """Split by *image* so the same scene never appears in train and validation."""
    idx = np.random.default_rng(seed).permutation(len(bases))
    n_val = max(1, int(round(len(bases) * val_frac)))
    return [bases[i] for i in idx[n_val:]], [bases[i] for i in idx[:n_val]]


def default_bases(n_scenes: int, seed: int) -> List[np.ndarray]:
    """Offline fallback: procedural scenes plus scikit-image photos."""
    return procedural_scenes(n_scenes, seed) + skimage_photos()


# --------------------------------------------------------------------------- manifests (real data)
def read_manifest(path: str | os.PathLike) -> List[dict]:
    """CSV with columns: path, cause[, severity]. Relative paths resolve against the CSV."""
    path = Path(path)
    rows = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            p = Path(row["path"])
            if not p.is_absolute():
                p = path.parent / p
            sev = row.get("severity")
            rows.append({"path": p, "cause": row["cause"].strip(),
                         "severity": float(sev) if sev not in (None, "") else None})
    return rows


def write_manifest(rows: Iterable[dict], path: str | os.PathLike) -> None:
    rows = list(rows)
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["path", "cause", "severity"])
        wr.writeheader()
        for r in rows:
            wr.writerow({"path": str(r["path"]), "cause": r["cause"],
                         "severity": "" if r.get("severity") is None else r["severity"]})


def bases_from_config(cfg: dict, verbose: bool = True):
    """Return (train_bases, val_bases, source_label) according to the ``data`` config block."""
    d = cfg["data"]
    if d.get("images"):
        bases = load_folder(d["images"], limit=d.get("limit"))
        if d.get("val_images"):
            return bases, load_folder(d["val_images"], limit=d.get("limit")), f"folder:{d['images']}"
        tr, va = split_bases(bases, d["val_fraction"], d["seed"])
        return tr, va, f"folder:{d['images']}"
    if verbose:
        print("No data.images set: using the offline fallback (procedural scenes + scikit-image photos).")
        print("For real results, point data.images at clean driving images (see README).")
    bases = default_bases(d["procedural_scenes"], d["seed"])
    tr, va = split_bases(bases, d["val_fraction"], d["seed"])
    return tr, va, "offline-fallback"
