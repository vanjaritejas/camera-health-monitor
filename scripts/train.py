#!/usr/bin/env python3
"""Train the feature model and the threshold baseline.

Examples
  python scripts/train.py                                   # offline fallback data
  python scripts/train.py --set data.images=data/bdd_clean data.n_train=30000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from camhealth.config import load_config  # noqa: E402
from camhealth.data import bases_from_config, build_feature_set  # noqa: E402
from camhealth.features import FEATURE_NAMES  # noqa: E402
from camhealth.metrics import frame_metrics  # noqa: E402
from camhealth.model import FeatureHealthModel, ThresholdBaseline  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--reuse-cache", action="store_true", help="reuse cached features if present")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    d, out_dir = cfg["data"], ROOT / cfg["output"]["model_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = d.get("workers") or max(1, (os.cpu_count() or 2) - 1)
    sev_range = tuple(d["severity_range"])

    cache_tr, cache_va = out_dir / "features_train.npz", out_dir / "features_val.npz"
    t0 = time.time()
    if args.reuse_cache and cache_tr.exists() and cache_va.exists():
        print("Reusing cached features.")
        tr, va = np.load(cache_tr), np.load(cache_va)
        Xtr, ytr, str_ = tr["X"], tr["y_cause"], tr["y_sev"]
        Xva, yva, sva = va["X"], va["y_cause"], va["y_sev"]
        source = str(tr["source"])
    else:
        bases_tr, bases_va, source = bases_from_config(cfg)
        print(f"Base images: {len(bases_tr)} train / {len(bases_va)} val  ({source}), workers={workers}")
        print(f"Rendering {d['n_train']} training samples")
        Xtr, ytr, str_ = build_feature_set(bases_tr, d["n_train"], d["seed"], workers, sev_range)
        print(f"Rendering {d['n_val']} validation samples")
        Xva, yva, sva = build_feature_set(bases_va, d["n_val"], d["seed"] + 1, workers, sev_range)
        np.savez_compressed(cache_tr, X=Xtr, y_cause=ytr, y_sev=str_, source=source)
        np.savez_compressed(cache_va, X=Xva, y_cause=yva, y_sev=sva, source=source)
    print(f"Feature sets ready in {time.time() - t0:.1f}s: train {Xtr.shape}, val {Xva.shape}")

    m = cfg["model"]
    t1 = time.time()
    model = FeatureHealthModel(m["max_iter"], m["learning_rate"], m["max_leaf_nodes"]).fit(Xtr, ytr, str_)
    print(f"Feature model trained in {time.time() - t1:.1f}s "
          f"(classifier {model.clf.n_iter_} iters, regressor {model.reg.n_iter_} iters)")
    baseline = ThresholdBaseline().fit(Xtr, ytr, str_)

    results = {}
    for name, mdl in [("feature_model", model), ("threshold_baseline", baseline)]:
        results[name] = frame_metrics(yva, sva, mdl.predict_proba(Xva), mdl.predict_severity(Xva))

    model.meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": source, "n_train": int(len(Xtr)), "n_val": int(len(Xva)),
        "severity_range": list(sev_range), "val_metrics": results["feature_model"],
    }
    model.save(out_dir / "feature_model.joblib")
    baseline.save(out_dir / "baseline.joblib")
    summary = {"data_source": source, "n_features": len(FEATURE_NAMES), "validation": results,
               "baseline_rules": baseline.params}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))

    print("\nValidation (unseen base images)")
    keys = list(results["feature_model"])
    print(f"  {'metric':28s} {'feature model':>14s} {'baseline':>10s}")
    for k in keys:
        print(f"  {k:28s} {results['feature_model'][k]:14.3f} {results['threshold_baseline'][k]:10.3f}")
    print(f"\nSaved {out_dir / 'feature_model.joblib'} and {out_dir / 'baseline.joblib'}")


if __name__ == "__main__":
    main()
