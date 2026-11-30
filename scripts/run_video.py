#!/usr/bin/env python3
"""Monitor a video, webcam, image folder or a synthetic demo and log camera-health events.

  python scripts/run_video.py --source dashcam.mp4 --out annotated.mp4
  python scripts/run_video.py --source 0 --show                 # webcam
  python scripts/run_video.py --source frames/ --fps 10
  python scripts/run_video.py --source synthetic:tour --out demo.mp4 --gif demo.gif
  python scripts/run_video.py --source synthetic:fog --model models/cnn.onnx
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from camhealth.config import load_config  # noqa: E402
from camhealth.data import list_images, procedural_scenes  # noqa: E402
from camhealth.degradations import DEGRADATIONS  # noqa: E402
from camhealth.model import load_predictor  # noqa: E402
from camhealth.monitor import CameraHealthMonitor, MonitorConfig  # noqa: E402
from camhealth.overlay import draw_hud  # noqa: E402
from camhealth.sequences import iter_clip  # noqa: E402


def synthetic_frames(spec: str, width: int = 640):
    """``synthetic:tour`` runs through every degradation; ``synthetic:<cause>`` runs one."""
    what = spec.split(":", 1)[1] if ":" in spec else "tour"
    causes = list(DEGRADATIONS) if what == "tour" else [what]
    scenes = procedural_scenes(len(causes) + 1, seed=777)
    for i, cause in enumerate(causes):
        for deg, _, _ in iter_clip(scenes[i], cause, seed=4242 + i, n_clean=25, n_ramp=75, n_hold=30, out_w=width):
            yield deg
        for deg, _, _ in iter_clip(scenes[i], "clear", seed=5151 + i, n_clean=30, n_ramp=0, n_hold=0, out_w=width):
            yield deg  # lens cleaned / condition passed: shows recovery


def open_source(source: str, fps_override: float | None):
    if source.startswith("synthetic"):
        return synthetic_frames(source), fps_override or 30.0
    p = Path(source)
    if p.is_dir():
        paths = list_images(p)
        if not paths:
            raise FileNotFoundError(f"no images in {p}")
        return (cv2.imread(str(x)) for x in paths), fps_override or 10.0
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise IOError(f"could not open video source {source!r}")
    fps = fps_override or cap.get(cv2.CAP_PROP_FPS) or 30.0

    def gen():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
        cap.release()

    return gen(), fps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--model", default=str(ROOT / "models" / "feature_model.joblib"))
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None, help="annotated video (.mp4)")
    ap.add_argument("--gif", default=None, help="small animated GIF preview")
    ap.add_argument("--gif-width", type=int, default=400)
    ap.add_argument("--gif-every", type=int, default=3, help="keep every Nth frame in the GIF")
    ap.add_argument("--gif-colors", type=int, default=128)
    ap.add_argument("--log", default=None, help="JSON with events and per-frame health")
    ap.add_argument("--show", action="store_true", help="display a live window (press q to quit)")
    ap.add_argument("--stride", type=int, default=1, help="assess every Nth frame, reuse in between")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--fps", type=float, default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    predictor = load_predictor(args.model)
    frames, fps = open_source(args.source, args.fps)
    monitor = CameraHealthMonitor(MonitorConfig.from_dict(cfg["monitor"]), fps=fps)

    writer, gif_frames, per_frame, lat = None, [], [], []
    assessment = None
    t_start = time.perf_counter()
    for i, frame in enumerate(frames):
        if frame is None:
            continue
        if args.max_frames and i >= args.max_frames:
            break
        if assessment is None or i % args.stride == 0:
            assessment = predictor.assess(frame)
            lat.append(assessment.latency_ms)
        state = monitor.update(assessment, i)
        per_frame.append({"frame": i, "status": state.status, "health": round(state.health, 2),
                          "raw_health": round(state.raw_health, 2), "cause": state.cause})
        if args.out or args.show or args.gif:
            vis = draw_hud(frame, state, monitor.history, fps=1000.0 / max(np.mean(lat[-30:]), 1e-3),
                           thresholds=(monitor.config.degraded_below, monitor.config.critical_below))
            if args.out:
                if writer is None:
                    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if args.gif and i % args.gif_every == 0:
                gw = args.gif_width
                small = cv2.resize(vis, (gw, int(gw * vis.shape[0] / vis.shape[1])), interpolation=cv2.INTER_AREA)
                gif_frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            if args.show:
                cv2.imshow("camera health", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()
    if args.gif and gif_frames:
        from PIL import Image

        imgs = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=args.gif_colors) for f in gif_frames]
        Path(args.gif).parent.mkdir(parents=True, exist_ok=True)
        imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=int(1000 * args.gif_every / fps), loop=0, optimize=True)

    n = len(per_frame)
    if n == 0:
        print("No frames were read from the source.")
        return 1
    share = {k: round(v / n, 3) for k, v in Counter(r["status"] for r in per_frame).items()}
    summary = {"source": args.source, "model": str(args.model), "predictor": predictor.name, "frames": n, "fps": fps,
               "status_share": share, "events": monitor.events,
               "mean_assess_ms": round(float(np.mean(lat)), 2) if lat else None,
               "wall_time_s": round(time.perf_counter() - t_start, 2)}
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        Path(args.log).write_text(json.dumps({**summary, "per_frame": per_frame}, indent=1))

    print(f"Frames: {n}  |  status share: {share}  |  mean assess {summary['mean_assess_ms']} ms")
    for e in monitor.events:
        print(f"  t={e['time_s']:7.2f}s  {e['from']:>8s} -> {e['to']:<8s} cause={e['cause']:<10s} health={e['health']}")
    for path in (args.out, args.gif, args.log):
        if path:
            print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
