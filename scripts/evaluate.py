#!/usr/bin/env python3
"""Evaluate the camera health monitor and write a report (figures + results.md).

  python scripts/evaluate.py                       # synthetic evaluation on held-out base images
  python scripts/evaluate.py --manifest acdc.csv   # also evaluate on real degraded images
  python scripts/evaluate.py --yolo                # add YOLO recall to the perception check
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from camhealth.config import load_config  # noqa: E402
from camhealth.data import bases_from_config, build_feature_set, load_bgr, random_view, read_manifest, render_sample, sample_spec  # noqa: E402
from camhealth.degradations import CAUSES, DEGRADATIONS, make_sample  # noqa: E402
from camhealth.features import extract  # noqa: E402
from camhealth.metrics import accuracy_by_severity, alert_metrics, confusion, frame_metrics, summarize_alerts  # noqa: E402
from camhealth.model import FeaturePredictor, load_model, severity_to_health  # noqa: E402
from camhealth.monitor import CameraHealthMonitor, MonitorConfig  # noqa: E402
from camhealth.perception import perception_retention  # noqa: E402
from camhealth.sequences import iter_clip  # noqa: E402

MODEL_COLOR, BASE_COLOR, TRUE_COLOR = "#1f6f8b", "#c9663d", "#555555"
CAUSE_COLORS = {"clear": "#9aa0a6", "fog": "#4c8bd6", "glare": "#e8a33d", "rain": "#3aa57a",
                "soiling": "#8a5a3c", "low_light": "#6c4fb3", "blur": "#d65f8f"}
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 9})


def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


# --------------------------------------------------------------------------- sections
def frame_level(model, baseline, cfg, val_bases, out):
    cache = ROOT / cfg["output"]["model_dir"] / "features_val.npz"
    if cache.exists():
        z = np.load(cache)
        X, y, s = z["X"], z["y_cause"], z["y_sev"]
    else:
        d = cfg["data"]
        X, y, s = build_feature_set(val_bases, d["n_val"], d["seed"] + 1, 1, tuple(d["severity_range"]))
    res = {}
    for name, mdl in [("feature_model", model), ("threshold_baseline", baseline)]:
        P, S = mdl.predict_proba(X), mdl.predict_severity(X)
        res[name] = {"metrics": frame_metrics(y, s, P, S), "acc_by_severity": accuracy_by_severity(y, s, P),
                     "confusion": confusion(y, P).tolist()}
        if name == "feature_model":
            S_model, P_model = S, P

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, name, title in [(axes[0], "feature_model", "Feature model"), (axes[1], "threshold_baseline", "Threshold baseline")]:
        cm = np.array(res[name]["confusion"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(CAUSES)), CAUSES, rotation=45, ha="right")
        ax.set_yticks(range(len(CAUSES)), CAUSES)
        for i in range(len(CAUSES)):
            for j in range(len(CAUSES)):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.55 else "black")
        ax.set_title(f"{title}: cause confusion (row-normalised)")
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    for k, c in enumerate(CAUSES):
        m = y == k
        ax.scatter(s[m], S_model[m], s=5, alpha=0.4, label=c, color=CAUSE_COLORS[c])
    ax.plot([0, 1], [0, 1], color="black", lw=1, ls="--")
    ax.set_xlabel("true severity")
    ax.set_ylabel("predicted severity")
    ax.set_title(f"Severity regression (MAE {res['feature_model']['metrics']['severity_mae']:.3f})")
    ax.legend(markerscale=3, fontsize=7, frameon=False)
    ax = axes[1]
    for name, col, lab in [("feature_model", MODEL_COLOR, "feature model"), ("threshold_baseline", BASE_COLOR, "baseline")]:
        d = res[name]["acc_by_severity"]
        ax.plot(list(d.keys()), list(d.values()), marker="o", color=col, label=lab)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("true severity bin")
    ax.set_ylabel("cause accuracy")
    ax.set_title("Cause accuracy by severity")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "severity.png")
    plt.close(fig)
    return res


def speed(model, val_bases, n=200):
    pred = FeaturePredictor(model)
    specs = sample_spec(n, 999)
    frames = [render_sample(val_bases, c, sv, sd) for c, sv, sd in specs]
    for f in frames[:10]:
        pred.assess(f)
    times = []
    for f in frames:
        t0 = time.perf_counter()
        pred.assess(f)
        times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    return {"mean_ms": float(t.mean()), "p95_ms": float(np.percentile(t, 95)), "fps_single_core": float(1000 / t.mean()),
            "input": "frames resized to 320 px wide before feature extraction"}


def perception(model, baseline, val_bases, n, out, yolo=None):
    rng = np.random.default_rng(2024)
    rows = []
    for i in range(n):
        base = val_bases[int(rng.integers(len(val_bases)))]
        clean = random_view(base, rng)
        cause = DEGRADATIONS[i % len(DEGRADATIONS)]
        sev = float(rng.uniform(0.0, 1.0))
        deg = make_sample(clean, cause, sev, seed=50_000 + i)
        r = perception_retention(clean, deg)
        if yolo is not None:
            r["yolo_recall"] = yolo.recall(clean, deg)
        x = extract(deg)[None]
        r.update(cause=cause, severity=sev,
                 health_model=float(severity_to_health(model.predict_severity(x))[0]),
                 health_baseline=float(severity_to_health(baseline.predict_severity(x))[0]))
        rows.append(r)
    comb = np.array([r["combined"] for r in rows])
    ok = ~np.isnan(comb)
    res = {"pairs": int(ok.sum())}
    for key in ("health_model", "health_baseline"):
        h = np.array([r[key] for r in rows])
        res[f"spearman_{key}_vs_retention"] = float(spearmanr(h[ok], comb[ok]).statistic)
    if yolo is not None:
        yr = np.array([r.get("yolo_recall", np.nan) for r in rows])
        okk = ~np.isnan(yr)
        if okk.sum() > 10:
            h = np.array([r["health_model"] for r in rows])
            res["spearman_health_model_vs_yolo_recall"] = float(spearmanr(h[okk], yr[okk]).statistic)
    h = np.array([r["health_model"] for r in rows])
    bins = [(0, 40), (40, 70), (70, 101)]
    res["retention_by_status"] = {}
    for (lo, hi), lab in zip(bins, ["CRITICAL (<40)", "DEGRADED (40-70)", "OK (>=70)"]):
        m = ok & (h >= lo) & (h < hi)
        res["retention_by_status"][lab] = {"n": int(m.sum()), "mean_retention": float(comb[m].mean()) if m.any() else None}

    causes = np.array([r["cause"] for r in rows])
    res["by_cause"] = {}
    for c in DEGRADATIONS:
        m = ok & (causes == c)
        crit = m & (h < 40)
        res["by_cause"][c] = {"spearman": float(spearmanr(h[m], comb[m]).statistic) if m.sum() > 5 else None,
                              "retention_when_critical": float(comb[crit].mean()) if crit.any() else None}
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for c in DEGRADATIONS:
        m = ok & (causes == c)
        ax.scatter(h[m], comb[m], s=8, alpha=0.5, label=c, color=CAUSE_COLORS[c])
    for t in (40, 70):
        ax.axvline(t, color="black", lw=0.8, ls=":")
    ax.set_xlabel("predicted health (feature model)")
    ax.set_ylabel("perception retention (ORB + edge F1)")
    ax.set_title(f"Low health predicts lost perception (Spearman {res['spearman_health_model_vs_retention']:.2f})")
    ax.legend(markerscale=2.5, fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "health_vs_perception.png")
    plt.close(fig)
    return res


def alerts(model, baseline, mon_cfg, val_bases, ev, out):
    n_clean, n_ramp, n_hold = ev["clip_frames"]
    plan = [(c, k) for c in DEGRADATIONS for k in range(ev["clips_per_cause"])] + [("clear", k) for k in range(ev["clean_clips"])]
    results = {"feature_model": [], "threshold_baseline": []}
    examples = {}
    for i, (cause, k) in enumerate(plan):
        base = val_bases[(i * 7 + k) % len(val_bases)]
        feats, sev = [], []
        for deg, _, s in iter_clip(base, cause, seed=10_000 + i, n_clean=n_clean, n_ramp=n_ramp, n_hold=n_hold):
            feats.append(extract(deg))
            sev.append(s)
        X, sev = np.stack(feats), np.array(sev)
        curves = {}
        for name, mdl in [("feature_model", model), ("threshold_baseline", baseline)]:
            P, S = mdl.predict_proba(X), mdl.predict_severity(X)
            mon = CameraHealthMonitor(mon_cfg, fps=ev["fps"])
            states = []
            for p, sv in zip(P, S):
                a = type("A", (), {"health": float(severity_to_health(sv)), "probs": dict(zip(CAUSES, p))})
                states.append(mon.update(a))
            statuses = [st.status for st in states]
            r = alert_metrics(sev, statuses, cause)
            r["cause"] = cause
            if cause != "clear" and r["detected"]:
                first = next(st for st in states if st.status != "OK")
                r["cause_reported_correctly"] = first.cause == cause
            results[name].append(r)
            curves[name] = (np.array([st.health for st in states]), statuses)
        if cause not in examples:
            examples[cause] = (sev, curves)
        print(f"\r  clips {i + 1}/{len(plan)}", end="", flush=True)
    print()

    summary = {name: summarize_alerts(rs, ev["fps"]) for name, rs in results.items()}
    for name, rs in results.items():
        cr = [r["cause_reported_correctly"] for r in rs if "cause_reported_correctly" in r]
        summary[name]["ALL_DEGRADED"]["cause_correct_at_first_alert"] = float(np.mean(cr)) if cr else None

    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharey=True)
    for ax, cause in zip(axes.ravel(), list(DEGRADATIONS) + ["clear"]):
        sev, curves = examples[cause]
        t = np.arange(len(sev)) / ev["fps"]
        ax.plot(t, 100 * (1 - sev), color=TRUE_COLOR, lw=1.2, ls="--", label="true health")
        for name, col, lab in [("feature_model", MODEL_COLOR, "feature model"), ("threshold_baseline", BASE_COLOR, "baseline")]:
            hcurve, statuses = curves[name]
            ax.plot(t, hcurve, color=col, lw=1.6, label=lab)
            if any(s != "OK" for s in statuses):
                ax.axvline(t[statuses.index(next(s for s in statuses if s != "OK"))], color=col, lw=1, ls=":")
        for thr in (70, 40):
            ax.axhline(thr, color="#bbbbbb", lw=0.8)
        ax.set_title(cause)
        ax.set_xlabel("seconds")
        ax.set_ylim(-2, 102)
    axes[0, 0].set_ylabel("health")
    axes[1, 0].set_ylabel("health")
    key = axes[1, 3]
    key.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    key.legend(handles, labels, frameon=False, loc="upper left", fontsize=9)
    key.text(0.02, 0.35, "Dotted line: first warning.\nGrey lines: warning (70) and\ncritical (40) thresholds.",
             transform=key.transAxes, fontsize=8.5, va="top", color="#444444")
    fig.suptitle("Alert timelines: dotted lines mark the first warning", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "alert_timelines.png")
    plt.close(fig)
    return summary


def real_manifest(model, path):
    rows = read_manifest(path)
    pred = FeaturePredictor(model)
    health, is_deg, correct, per = [], [], [], {}
    for r in rows:
        a = pred.assess(load_bgr(r["path"]))
        health.append(a.health)
        is_deg.append(r["cause"] != "clear")
        if r["cause"] in CAUSES:
            correct.append(a.cause == r["cause"])
        per.setdefault(r["cause"], []).append(a.health)
    from sklearn.metrics import roc_auc_score

    health, is_deg = np.array(health), np.array(is_deg)
    return {
        "images": len(rows),
        "detection_auroc": float(roc_auc_score(is_deg, -health)) if 0 < is_deg.sum() < len(is_deg) else None,
        "cause_accuracy_on_known_labels": float(np.mean(correct)) if correct else None,
        "mean_health_by_label": {k: float(np.mean(v)) for k, v in sorted(per.items())},
    }


# --------------------------------------------------------------------------- report
def write_markdown(rep: dict, out: Path):
    fm, bl = rep["frame"]["feature_model"]["metrics"], rep["frame"]["threshold_baseline"]["metrics"]
    L = [f"# Evaluation report", "",
         f"Data source: `{rep['data_source']}`. Validation uses base images never seen in training.", ""]
    if rep["data_source"] == "offline-fallback":
        L += ["> These numbers come from the offline fallback (procedural scenes + scikit-image photos). "
              "They show the pipeline works; regenerate them with real clean driving images before quoting them.", ""]
    L += ["## Per-frame results", "", "| metric | feature model | threshold baseline |", "|---|---|---|"]
    for k in fm:
        L.append(f"| {k} | {fmt(fm[k])} | {fmt(bl[k])} |")
    sp = rep["speed"]
    L += ["", f"Inference: {sp['mean_ms']:.1f} ms mean, {sp['p95_ms']:.1f} ms p95 per frame "
              f"(~{sp['fps_single_core']:.0f} FPS on one CPU core).", "",
          "![confusion](confusion_matrix.png)", "", "![severity](severity.png)", "",
          "## Alert latency on video clips", "",
          "Each clip has 1 s of clean video, a 3 s ramp to full severity, then 1 s at full severity. "
          "`severity at alert` is how degraded the view truly was when the first warning fired (lower is better; "
          "0.30 is where true health crosses the 70 warning line).", "",
          "| cause | model: detected | model: median severity at alert | model: median latency (ms) | baseline: detected | baseline: median severity at alert |",
          "|---|---|---|---|---|---|"]
    am, ab = rep["alerts"]["feature_model"], rep["alerts"]["threshold_baseline"]
    for c in list(DEGRADATIONS) + ["ALL_DEGRADED"]:
        if c in am:
            L.append(f"| {c} | {fmt(am[c]['detection_rate'], 2)} | {fmt(am[c]['median_severity_at_alert'], 2)} | "
                     f"{fmt(am[c]['median_latency_ms'], 0)} | {fmt(ab[c]['detection_rate'], 2)} | {fmt(ab[c]['median_severity_at_alert'], 2)} |")
    if "clear" in am:
        L += ["", f"False alarms on healthy clips: model {fmt(am['clear']['clips_with_false_alarm'], 2)} of clips "
                  f"({fmt(am['clear']['frames_in_alert'], 3)} of frames); baseline {fmt(ab['clear']['clips_with_false_alarm'], 2)} of clips."]
    L += [f"Cause named correctly at the first alert: model {fmt(am['ALL_DEGRADED'].get('cause_correct_at_first_alert'), 2)}, "
          f"baseline {fmt(ab['ALL_DEGRADED'].get('cause_correct_at_first_alert'), 2)}.", "",
          "![timelines](alert_timelines.png)", "", "## Does the warning matter for perception?", ""]
    pr = rep["perception"]
    L += [f"Spearman correlation between predicted health and perception retention: "
          f"model {pr['spearman_health_model_vs_retention']:.2f}, baseline {pr['spearman_health_baseline_vs_retention']:.2f} "
          f"({pr['pairs']} clean/degraded pairs).", "", "| monitor status | pairs | mean retention |", "|---|---|---|"]
    for k, v in pr["retention_by_status"].items():
        L.append(f"| {k} | {v['n']} | {fmt(v['mean_retention'], 2)} |")
    L += ["", "| cause | Spearman (health vs retention) | mean retention when CRITICAL |", "|---|---|---|"]
    for c, v in pr.get("by_cause", {}).items():
        L.append(f"| {c} | {fmt(v['spearman'], 2)} | {fmt(v['retention_when_critical'], 2)} |")
    L += ["", "Fog and blur degrade the whole frame, so perception collapses as health drops. Dirt, glare and rain "
          "cover part of the frame, so some structure survives even at low health: a per-region health map is a "
          "natural extension.", "", "![perception](health_vs_perception.png)", ""]
    if rep.get("real"):
        r = rep["real"]
        L += ["## Real degraded images", "", f"Images: {r['images']}. Detection AUROC: {fmt(r['detection_auroc'])}. "
              f"Cause accuracy on known labels: {fmt(r['cause_accuracy_on_known_labels'])}.", ""]
        for k, v in r["mean_health_by_label"].items():
            L.append(f"- {k}: mean health {v:.1f}")
    (out / "results.md").write_text("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--manifest", default=None, help="CSV of real images: path,cause[,severity]")
    ap.add_argument("--yolo", action="store_true", help="add YOLO recall (needs ultralytics)")
    ap.add_argument("--quick", action="store_true", help="smaller evaluation for a fast check")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    ev = cfg["eval"]
    if args.quick:
        ev.update(clips_per_cause=2, clean_clips=3, perception_pairs=120)
    mdir = ROOT / cfg["output"]["model_dir"]
    out = ROOT / cfg["output"]["report_dir"]
    out.mkdir(parents=True, exist_ok=True)
    model, baseline = load_model(mdir / "feature_model.joblib"), load_model(mdir / "baseline.joblib")
    _, val_bases, source = bases_from_config(cfg, verbose=False)
    yolo = None
    if args.yolo:
        from camhealth.perception import YoloRetention
        yolo = YoloRetention()

    rep = {"data_source": source}
    print("1/4 per-frame metrics")
    rep["frame"] = frame_level(model, baseline, cfg, val_bases, out)
    print("2/4 speed")
    rep["speed"] = speed(model, val_bases)
    print("3/4 perception retention")
    rep["perception"] = perception(model, baseline, val_bases, ev["perception_pairs"], out, yolo)
    print("4/4 alert latency on video clips")
    rep["alerts"] = alerts(model, baseline, MonitorConfig.from_dict(cfg["monitor"]), val_bases, ev, out)
    if args.manifest:
        print("extra: real-image manifest")
        rep["real"] = real_manifest(model, args.manifest)
    (out / "metrics.json").write_text(json.dumps(rep, indent=2))
    write_markdown(rep, out)
    print(f"Report written to {out / 'results.md'}")


if __name__ == "__main__":
    main()
