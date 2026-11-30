import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from camhealth.data import build_feature_set, procedural_scenes  # noqa: E402
from camhealth.metrics import alert_metrics, summarize_alerts  # noqa: E402
from camhealth.model import FeatureHealthModel  # noqa: E402
from camhealth.monitor import CameraHealthMonitor  # noqa: E402
from camhealth.overlay import draw_hud  # noqa: E402
from camhealth.sequences import make_clip  # noqa: E402


def test_clip_ramps_and_overlay_draws():
    base = procedural_scenes(1, seed=5)[0]
    clip = make_clip(base, "fog", seed=1, n_clean=5, n_ramp=10, n_hold=5)
    assert len(clip.frames) == 20 and clip.severity[0] == 0 and clip.severity[-1] == 1
    mon = CameraHealthMonitor()
    st = mon.update(type("A", (), {"health": 30.0, "probs": {"fog": 1.0}}))
    vis = draw_hud(clip.frames[-1], st, mon.history)
    assert vis.shape == clip.frames[-1].shape


def test_alert_metrics():
    sev = np.concatenate([np.zeros(10), np.linspace(0, 1, 20)])
    statuses = ["OK"] * 20 + ["DEGRADED"] * 10
    r = alert_metrics(sev, statuses, "fog")
    assert r["detected"] and r["severity_at_alert"] > 0.3
    r["cause"] = "fog"
    c = alert_metrics(np.zeros(30), ["OK"] * 30, "clear")
    c["cause"] = "clear"
    s = summarize_alerts([r, c])
    assert s["clear"]["clips_with_false_alarm"] == 0.0 and s["fog"]["detection_rate"] == 1.0


def test_run_video_end_to_end():
    import run_video

    bases = procedural_scenes(6, seed=2)
    X, y, s = build_feature_set(bases, 210, seed=4, progress=False)
    with tempfile.TemporaryDirectory() as d:
        mp = Path(d) / "m.joblib"
        FeatureHealthModel(max_iter=40).fit(X, y, s).save(mp)
        out, log, gif = Path(d) / "o.mp4", Path(d) / "log.json", Path(d) / "o.gif"
        rc = run_video.main(["--source", "synthetic:soiling", "--model", str(mp), "--out", str(out),
                             "--log", str(log), "--gif", str(gif), "--max-frames", "60"])
        assert rc == 0 and out.stat().st_size > 0 and gif.stat().st_size > 0
        data = json.loads(log.read_text())
        assert data["frames"] == 60 and len(data["per_frame"]) == 60
        cap = cv2.VideoCapture(str(out))
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 60
