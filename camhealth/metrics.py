"""Evaluation metrics shared by training and evaluation scripts."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from .degradations import CAUSES
from .model import severity_to_health


def frame_metrics(y_cause, y_sev, proba, sev_pred) -> dict:
    """Per-frame metrics for one model on a labelled set."""
    y_cause = np.asarray(y_cause)
    pred = proba.argmax(axis=1)
    degraded = (y_cause != 0).astype(int)
    health = severity_to_health(sev_pred)
    out = {
        "cause_accuracy": float(accuracy_score(y_cause, pred)),
        "cause_macro_f1": float(f1_score(y_cause, pred, average="macro", labels=list(range(len(CAUSES))), zero_division=0)),
        "severity_mae": float(np.mean(np.abs(np.asarray(y_sev) - sev_pred))),
        "detection_auroc": float(roc_auc_score(degraded, -health)) if 0 < degraded.sum() < len(degraded) else float("nan"),
    }
    # operating point used by the monitor: DEGRADED below health 70
    flagged = health < 70
    clean = degraded == 0
    out["false_alarm_rate@70"] = float(flagged[clean].mean()) if clean.any() else float("nan")
    strong = np.asarray(y_sev) >= 0.4
    out["miss_rate@70_sev>=0.4"] = float((~flagged[strong]).mean()) if strong.any() else float("nan")
    return out


def confusion(y_cause, proba, normalize=True) -> np.ndarray:
    cm = confusion_matrix(y_cause, proba.argmax(axis=1), labels=list(range(len(CAUSES)))).astype(float)
    if normalize:
        cm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    return cm


def accuracy_by_severity(y_cause, y_sev, proba, bins=(0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0001)) -> dict:
    y_cause, y_sev = np.asarray(y_cause), np.asarray(y_sev)
    pred = proba.argmax(axis=1)
    out = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (y_cause != 0) & (y_sev >= lo) & (y_sev < hi)
        if m.any():
            out[f"{lo:.2f}-{min(hi, 1.0):.2f}"] = float((pred[m] == y_cause[m]).mean())
    return out


def alert_metrics(true_sev: np.ndarray, statuses: list, cause: str, alert_at: float = 0.30) -> dict:
    """Alert behaviour on one clip.

    ``onset`` is the first frame whose true severity reaches ``alert_at`` (health 70).
    Latency is in frames (negative = warned before that point).
    ``severity_at_alert`` is the true severity when the first warning fired,
    the number that matters for "did it warn early enough?".
    """
    alerted = np.array([s != "OK" for s in statuses])
    first_alert = int(np.argmax(alerted)) if alerted.any() else None
    if cause == "clear":
        return {"false_alarm": bool(alerted.any()), "alert_frame_frac": float(alerted.mean())}
    onset_idx = np.where(true_sev >= alert_at)[0]
    onset = int(onset_idx[0]) if len(onset_idx) else None
    return {
        "detected": first_alert is not None,
        "latency_frames": None if (first_alert is None or onset is None) else first_alert - onset,
        "severity_at_alert": None if first_alert is None else float(true_sev[first_alert]),
        "premature": bool(first_alert is not None and true_sev[first_alert] == 0),
    }


def summarize_alerts(results: list[dict], fps: float = 30.0) -> dict:
    """Aggregate alert_metrics over many clips, per cause and overall."""
    out = {}
    causes = sorted({r["cause"] for r in results})
    for c in causes + ["ALL_DEGRADED"]:
        rs = [r for r in results if (r["cause"] == c if c != "ALL_DEGRADED" else r["cause"] != "clear")]
        if not rs:
            continue
        if c == "clear":
            out[c] = {"clips": len(rs),
                      "clips_with_false_alarm": float(np.mean([r["false_alarm"] for r in rs])),
                      "frames_in_alert": float(np.mean([r["alert_frame_frac"] for r in rs]))}
            continue
        lat = [r["latency_frames"] for r in rs if r["latency_frames"] is not None]
        sev = [r["severity_at_alert"] for r in rs if r["severity_at_alert"] is not None]
        out[c] = {
            "clips": len(rs),
            "detection_rate": float(np.mean([r["detected"] for r in rs])),
            "median_latency_frames": float(np.median(lat)) if lat else None,
            "median_latency_ms": float(np.median(lat) * 1000 / fps) if lat else None,
            "median_severity_at_alert": float(np.median(sev)) if sev else None,
            "p90_severity_at_alert": float(np.percentile(sev, 90)) if sev else None,
            "premature_rate": float(np.mean([r["premature"] for r in rs])),
        }
    return out
