"""Health models and the predictor interface used by the monitor, CLI and app.

Every model exposes ``predict_proba(X) -> (n, len(CAUSES))`` and
``predict_severity(X) -> (n,)`` on feature matrices, so the feature model and
the baseline are interchangeable. ``load_predictor`` also accepts an exported
CNN (``.onnx``), which works on raw frames instead of features.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .degradations import CAUSES
from .features import FEATURE_NAMES, extract

FEATURE_IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}


@dataclass
class Assessment:
    health: float          # 0 = blind, 100 = perfect view
    severity: float        # 0..1, model estimate of how degraded the view is
    cause: str             # most likely label, may be "clear"
    likely_problem: str    # most likely non-clear cause (useful once an alert fires)
    probs: dict            # cause -> probability
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["probs"] = {k: round(float(v), 4) for k, v in self.probs.items()}
        return d


def severity_to_health(sev) -> np.ndarray:
    return 100.0 * (1.0 - np.clip(np.asarray(sev, dtype=np.float64), 0.0, 1.0))


def _make_assessment(p: np.ndarray, sev: float, latency_ms: float, causes=CAUSES) -> Assessment:
    probs = {c: float(v) for c, v in zip(causes, p)}
    non_clear = {c: v for c, v in probs.items() if c != "clear"}
    return Assessment(
        health=float(severity_to_health(sev)),
        severity=float(sev),
        cause=max(probs, key=probs.get),
        likely_problem=max(non_clear, key=non_clear.get),
        probs=probs,
        latency_ms=latency_ms,
    )


# --------------------------------------------------------------------------- feature model
class FeatureHealthModel:
    """Gradient-boosted trees on hand-crafted features: one classifier for the
    cause, one regressor for severity. Trains in seconds, runs in ~1 ms."""

    kind = "feature-gbm"

    def __init__(self, max_iter: int = 400, learning_rate: float = 0.06, max_leaf_nodes: int = 31,
                 random_state: int = 0):
        common = dict(max_iter=max_iter, learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
                      l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                      n_iter_no_change=25, random_state=random_state)
        self.clf = HistGradientBoostingClassifier(**common)
        self.reg = HistGradientBoostingRegressor(**common)
        self.feature_names = list(FEATURE_NAMES)
        self.causes = list(CAUSES)
        self.meta: dict = {}

    def fit(self, X: np.ndarray, y_cause: np.ndarray, y_sev: np.ndarray) -> "FeatureHealthModel":
        self.clf.fit(X, y_cause)
        self.reg.fit(X, y_sev)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = self.clf.predict_proba(X)
        out = np.zeros((len(X), len(self.causes)), np.float64)
        out[:, self.clf.classes_.astype(int)] = p  # robust if a class was missing in training
        return out

    def predict_severity(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.reg.predict(X), 0.0, 1.0)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"kind": self.kind, "clf": self.clf, "reg": self.reg,
                     "feature_names": self.feature_names, "causes": self.causes, "meta": self.meta}, path)

    @classmethod
    def from_payload(cls, payload: dict) -> "FeatureHealthModel":
        m = cls.__new__(cls)
        m.clf, m.reg = payload["clf"], payload["reg"]
        m.feature_names, m.causes, m.meta = payload["feature_names"], payload["causes"], payload.get("meta", {})
        return m


# --------------------------------------------------------------------------- baseline
class ThresholdBaseline:
    """What a simple rule-based monitor would do: one classic metric per problem,
    flagged when it leaves the range seen on clean images.

    Thresholds are calibrated on training data (1st/99th percentile of clean
    images), so the comparison with the learned model is fair.
    """

    kind = "threshold-baseline"
    RULES = [
        ("mean", "low_light"),               # under-exposure
        ("frac_saturated", "glare"),         # blown-out pixels
        ("dark_channel_mean", "fog"),        # haze raises the dark channel
        ("log_lap_var", "blur"),             # classic sharpness metric
        ("cell_sharp_min", "soiling"),       # one region much blurrier than the rest
        ("bright_residual_frac", "rain"),    # thin bright streaks
    ]

    def __init__(self):
        self.causes = list(CAUSES)
        self.params: list[dict] = []

    def fit(self, X: np.ndarray, y_cause: np.ndarray, y_sev: np.ndarray | None = None) -> "ThresholdBaseline":
        clean = X[y_cause == 0]
        self.params = []
        for feat, cause in self.RULES:
            j = FEATURE_IDX[feat]
            target = X[y_cause == self.causes.index(cause), j]
            c = clean[:, j]
            high = np.median(target) > np.median(c)
            thr = float(np.percentile(c, 99 if high else 1))
            dev = (target - thr) if high else (thr - target)
            full = float(np.percentile(dev[dev > 0], 90)) if np.any(dev > 0) else 1.0
            self.params.append({"feature": feat, "cause": cause, "high": bool(high), "thr": thr, "full": max(full, 1e-6)})
        return self

    def _deviations(self, X: np.ndarray) -> np.ndarray:
        D = np.zeros((len(X), len(self.params)))
        for k, p in enumerate(self.params):
            v = X[:, FEATURE_IDX[p["feature"]]]
            d = (v - p["thr"]) if p["high"] else (p["thr"] - v)
            D[:, k] = np.clip(d / p["full"], 0, None)
        return D

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        D = self._deviations(X)
        out = np.zeros((len(X), len(self.causes)))
        flagged = D.max(axis=1) > 0
        out[~flagged, 0] = 1.0
        best = D.argmax(axis=1)
        for i in np.where(flagged)[0]:
            out[i, self.causes.index(self.params[best[i]]["cause"])] = 1.0
        return out

    def predict_severity(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self._deviations(X).max(axis=1), 0.0, 1.0)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"kind": self.kind, "params": self.params, "causes": self.causes}, path)

    @classmethod
    def from_payload(cls, payload: dict) -> "ThresholdBaseline":
        m = cls()
        m.params, m.causes = payload["params"], payload["causes"]
        return m


def load_model(path: str | Path):
    payload = joblib.load(path)
    kind = payload.get("kind")
    if kind == FeatureHealthModel.kind:
        if payload["feature_names"] != list(FEATURE_NAMES):
            raise ValueError(f"{path} was trained with a different feature set; retrain with scripts/train.py")
        return FeatureHealthModel.from_payload(payload)
    if kind == ThresholdBaseline.kind:
        return ThresholdBaseline.from_payload(payload)
    raise ValueError(f"unknown model kind {kind!r} in {path}")


# --------------------------------------------------------------------------- predictors
class FeaturePredictor:
    """Frame -> Assessment using any feature-based model."""

    def __init__(self, model):
        self.model = load_model(model) if isinstance(model, (str, Path)) else model
        self.name = getattr(self.model, "kind", "model")

    def assess(self, frame: np.ndarray) -> Assessment:
        t0 = time.perf_counter()
        x = extract(frame)[None]
        p = self.model.predict_proba(x)[0]
        sev = float(self.model.predict_severity(x)[0])
        return _make_assessment(p, sev, (time.perf_counter() - t0) * 1000.0, self.model.causes)

    def assess_features(self, X: np.ndarray) -> list[Assessment]:
        P = self.model.predict_proba(X)
        S = self.model.predict_severity(X)
        return [_make_assessment(p, float(s), 0.0, self.model.causes) for p, s in zip(P, S)]


def load_predictor(path: str | Path):
    path = Path(path)
    if path.suffix.lower() == ".onnx":
        from .onnx_backend import OnnxPredictor
        return OnnxPredictor(path)
    return FeaturePredictor(path)
