"""Interactive demo:  streamlit run app/streamlit_app.py"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from camhealth.config import load_config  # noqa: E402
from camhealth.data import procedural_scenes  # noqa: E402
from camhealth.degradations import DEGRADATIONS, apply_degradation  # noqa: E402
from camhealth.features import extract  # noqa: E402
from camhealth.model import load_predictor  # noqa: E402
from camhealth.monitor import CameraHealthMonitor, MonitorConfig  # noqa: E402
from camhealth.overlay import CAUSE_TEXT, draw_hud  # noqa: E402

st.set_page_config(page_title="Camera Health Monitor", page_icon="📷", layout="wide")
CFG = load_config()
MON = MonitorConfig.from_dict(CFG["monitor"])
STATUS_COLOR = {"OK": "#2ea85e", "DEGRADED": "#f5a014", "CRITICAL": "#dc3434"}


@st.cache_resource
def get_predictor(path: str):
    return load_predictor(path)


@st.cache_data
def sample_scene() -> np.ndarray:
    return procedural_scenes(1, seed=11)[0]


def status_for(health: float) -> str:
    if health < MON.critical_below:
        return "CRITICAL"
    return "DEGRADED" if health < MON.degraded_below else "OK"


def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def region_heatmap(frame: np.ndarray) -> np.ndarray:
    """Overlay the 4x4 sharpness grid: red cells are much blurrier than the rest."""
    _, maps = extract(frame, return_maps=True)
    sharp = maps["cell_sharpness"]
    rel = np.clip((sharp - np.median(sharp) + 3.0) / 3.0, 0, 1)  # 0 = far below median
    heat = cv2.resize((255 * (1 - rel)).astype(np.uint8), (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    colored = cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO)
    return cv2.addWeighted(frame, 0.6, colored, 0.4, 0)


st.title("📷 Camera Health Monitor")
st.caption("Detects when a camera can't see properly (fog, glare, rain, dirt, darkness, blur) and says why.")

with st.sidebar:
    model_path = st.text_input("Model file", str(ROOT / "models" / "feature_model.joblib"))
    mode = st.radio("Check", ["An image", "A video"])
    st.markdown(f"Warning below **{MON.degraded_below:.0f}**, critical below **{MON.critical_below:.0f}** health.")

if not Path(model_path).exists():
    st.error(f"No model at {model_path}. Train one with `python scripts/train.py`.")
    st.stop()
predictor = get_predictor(model_path)

if mode == "An image":
    up = st.file_uploader("Upload a camera frame", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if up is not None:
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("That file could not be read as an image. Try a JPG or PNG.")
            st.stop()
    else:
        img = sample_scene()
        st.info("Showing a built-in sample scene. Upload your own frame to test it.")

    c1, c2 = st.columns([1, 1])
    with c1:
        problem = st.selectbox("Add a problem to test the monitor", ["none"] + list(DEGRADATIONS),
                               format_func=lambda c: "none" if c == "none" else CAUSE_TEXT[c])
    with c2:
        severity = st.slider("Problem severity", 0.0, 1.0, 0.5, 0.05, disabled=problem == "none")
    frame = img if problem == "none" else apply_degradation(img, problem, severity, seed=7)

    a = predictor.assess(frame)
    status = status_for(a.health)
    left, right = st.columns([3, 2])
    with left:
        show_heat = st.toggle("Show which regions are blurry", value=False)
        st.image(to_rgb(region_heatmap(frame) if show_heat else frame))
    with right:
        st.markdown(f"<h2 style='color:{STATUS_COLOR[status]};margin-bottom:0'>{status}</h2>", unsafe_allow_html=True)
        st.metric("Health", f"{a.health:.0f} / 100")
        if status != "OK":
            st.write(f"Most likely cause: **{CAUSE_TEXT[a.likely_problem]}**")
        probs = pd.DataFrame({"probability": a.probs}).rename(index=CAUSE_TEXT)
        st.bar_chart(probs, horizontal=True)
        st.caption(f"Assessed in {a.latency_ms:.1f} ms")

else:
    up = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv"])
    max_frames = st.slider("Frames to analyse", 50, 3000, 600, 50)
    stride = st.slider("Assess every Nth frame", 1, 10, 1)
    if up is None:
        st.info("Upload dashcam or security-camera footage to see the health timeline and alerts.")
        st.stop()
    with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as fh:
        fh.write(up.read())
        src = fh.name
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    mon = CameraHealthMonitor(MON, fps=fps)
    out_path = str(Path(tempfile.gettempdir()) / "camera_health_annotated.mp4")
    writer, rows, a = None, [], None
    bar = st.progress(0.0, text="Analysing video")
    for i in range(max_frames):
        ok, frame = cap.read()
        if not ok:
            break
        if a is None or i % stride == 0:
            a = predictor.assess(frame)
        s = mon.update(a, i)
        rows.append({"second": i / fps, "health": s.health, "status": s.status, "cause": s.cause})
        vis = draw_hud(frame, s, mon.history)
        if writer is None:
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (vis.shape[1], vis.shape[0]))
        writer.write(vis)
        bar.progress((i + 1) / max_frames, text=f"Analysing frame {i + 1}")
    cap.release()
    if writer is not None:
        writer.release()
    bar.empty()
    if not rows:
        st.error("No frames could be read from that video.")
        st.stop()
    df = pd.DataFrame(rows)
    share = df["status"].value_counts(normalize=True)
    cols = st.columns(3)
    for col, name in zip(cols, ["OK", "DEGRADED", "CRITICAL"]):
        col.metric(f"Time {name}", f"{100 * share.get(name, 0):.0f}%")
    st.line_chart(df.set_index("second")["health"])
    st.subheader("Alerts")
    if mon.events:
        st.dataframe(pd.DataFrame(mon.events), hide_index=True)
    else:
        st.write("No alerts: the camera view stayed healthy.")
    with open(out_path, "rb") as fh:
        st.download_button("Download annotated video", fh, file_name="camera_health_annotated.mp4", mime="video/mp4")
