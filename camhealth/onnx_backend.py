"""Run the exported CNN (see cnn/export_onnx.py) with ONNX Runtime.

Only needs ``onnxruntime`` at inference time, not PyTorch, so the same model
runs on a laptop, a Raspberry Pi or a Jetson.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .degradations import CAUSES
from .model import _make_assessment

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(frame_bgr: np.ndarray, width: int = 256, height: int = 192) -> np.ndarray:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


class OnnxPredictor:
    def __init__(self, path: str | Path):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(path), providers=ort.get_available_providers())
        self.input_name = self.sess.get_inputs()[0].name
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.causes = tuple(json.loads(meta["causes"])) if "causes" in meta else CAUSES
        self.width = int(meta.get("input_width", 256))
        self.height = int(meta.get("input_height", 192))
        self.name = "cnn-onnx"

    def assess(self, frame: np.ndarray):
        t0 = time.perf_counter()
        logits, sev = self.sess.run(None, {self.input_name: preprocess(frame, self.width, self.height)})
        z = logits[0] - logits[0].max()
        p = np.exp(z) / np.exp(z).sum()
        s = float(np.clip(np.ravel(sev)[0], 0, 1))
        return _make_assessment(p, s, (time.perf_counter() - t0) * 1000.0, self.causes)
