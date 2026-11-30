#!/usr/bin/env python3
"""Compare any number of trained models on the same held-out validation frames.

  python scripts/compare_models.py                                   # feature model vs CNN (if exported)
  python scripts/compare_models.py --models models/feature_model.joblib models/cnn.onnx --n 2100

Every model sees exactly the same rendered frames (same base images, causes, severities and seeds
as the validation split used by scripts/train.py and cnn/train_cnn.py), so the numbers are directly
comparable. Results are printed as a Markdown table and saved to reports/latest/model_comparison.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from camhealth.config import load_config  # noqa: E402
from camhealth.data import bases_from_config, render_sample, sample_spec  # noqa: E402
from camhealth.degradations import CAUSE_TO_IDX, CAUSES  # noqa: E402
from camhealth.metrics import frame_metrics  # noqa: E402
from camhealth.model import load_predictor  # noqa: E402

LABELS = {
    "cause_accuracy": ("Cause identified correctly", "{:.1%}"),
    "cause_macro_f1": ("Cause macro F1", "{:.3f}"),
    "severity_mae": ("Severity error (MAE, 0-1)", "{:.3f}"),
    "detection_auroc": ("Degraded vs clean (AUROC)", "{:.3f}"),
    "false_alarm_rate@70": ("Clean frames flagged (health < 70)", "{:.1%}"),
    "miss_rate@70_sev>=0.4": ("Strong problems missed (severity >= 0.4)", "{:.1%}"),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--n", type=int, default=None, help="validation frames (default: data.n_val)")
    ap.add_argument("--out", default=str(ROOT / "reports" / "latest" / "model_comparison.json"))
    args = ap.parse_args(argv)

    models = args.models or [str(p) for p in (ROOT / "models" / "feature_model.joblib", ROOT / "models" / "cnn.onnx")
                             if p.exists()]
    cfg = load_config(args.config, args.set)
    d = cfg["data"]
    _, val_bases, source = bases_from_config(cfg)
    specs = sample_spec(args.n or d["n_val"], d["seed"] + 1, tuple(d["severity_range"]))
    print(f"Rendering {len(specs)} validation frames (source: {source})")
    frames = [render_sample(val_bases, c, s, seed) for c, s, seed in specs]
    y = np.array([CAUSE_TO_IDX[c] for c, _, _ in specs])
    sev = np.array([s for _, s, _ in specs], np.float32)

    results = {}
    for path in models:
        pred = load_predictor(path)
        pred.assess(frames[0])  # warm-up (session creation, caches)
        P, S, ms = [], [], []
        for f in frames:
            t0 = time.perf_counter()
            a = pred.assess(f)
            ms.append((time.perf_counter() - t0) * 1000)
            P.append([a.probs[c] for c in CAUSES])
            S.append(a.severity)
        m = frame_metrics(y, sev, np.stack(P), np.array(S))
        m["latency_ms_mean"] = float(np.mean(ms))
        results[Path(path).name] = m
        print(f"  {Path(path).name}: done")

    names = list(results)
    print("\n| Metric | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for key, (label, fmt) in LABELS.items():
        print(f"| {label} | " + " | ".join(fmt.format(results[n][key]) for n in names) + " |")
    print("| Mean time per frame (ms) | " + " | ".join(f"{results[n]['latency_ms_mean']:.1f}" for n in names) + " |")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"data_source": source, "n_frames": len(specs), "results": results}, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
