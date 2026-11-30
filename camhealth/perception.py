"""How much of what a perception system could see survives the degradation?

Because every degraded image has a clean twin with identical geometry, we can
measure lost perception without any human labels:
  * ORB retention: share of clean keypoints still matched at the same place
    (feature tracking / visual odometry proxy).
  * Edge F1: agreement of edge maps (lane-line / boundary detection proxy).
  * YOLO recall (optional, needs ``ultralytics``): share of objects detected on
    the clean frame that are still detected on the degraded frame.

The evaluation checks that a low health score predicts low retention, i.e.
that the warning means something for downstream perception.
"""
from __future__ import annotations

import cv2
import numpy as np


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def orb_retention(clean: np.ndarray, degraded: np.ndarray, n_features: int = 500, tol: float = 3.0) -> float:
    orb = cv2.ORB_create(n_features)
    kp1, d1 = orb.detectAndCompute(_gray(clean), None)
    if d1 is None or len(kp1) == 0:
        return float("nan")
    kp2, d2 = orb.detectAndCompute(_gray(degraded), None)
    if d2 is None or len(kp2) == 0:
        return 0.0
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    good = 0
    for m in matches:
        (x1, y1), (x2, y2) = kp1[m.queryIdx].pt, kp2[m.trainIdx].pt
        if (x1 - x2) ** 2 + (y1 - y2) ** 2 <= tol * tol:
            good += 1
    return good / len(kp1)


def edge_f1(clean: np.ndarray, degraded: np.ndarray, tol: int = 2) -> float:
    e1 = cv2.Canny(_gray(clean), 50, 150) > 0
    e2 = cv2.Canny(_gray(degraded), 50, 150) > 0
    if e1.sum() == 0:
        return float("nan")
    if e2.sum() == 0:
        return 0.0
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    d1 = cv2.dilate(e1.astype(np.uint8), kern) > 0
    d2 = cv2.dilate(e2.astype(np.uint8), kern) > 0
    precision = (e2 & d1).sum() / e2.sum()
    recall = (e1 & d2).sum() / e1.sum()
    return float(2 * precision * recall / (precision + recall + 1e-9))


def perception_retention(clean: np.ndarray, degraded: np.ndarray) -> dict:
    orb = orb_retention(clean, degraded)
    edge = edge_f1(clean, degraded)
    vals = [v for v in (orb, edge) if not np.isnan(v)]
    return {"orb": orb, "edge_f1": edge, "combined": float(np.mean(vals)) if vals else float("nan")}


class YoloRetention:
    """Optional: object-detection recall on degraded vs clean frames."""

    def __init__(self, weights: str = "yolov8n.pt", conf: float = 0.35):
        from ultralytics import YOLO  # optional dependency

        self.model = YOLO(weights)
        self.conf = conf

    def _detect(self, img):
        r = self.model(img, conf=self.conf, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy()

    @staticmethod
    def _iou(a, b):
        x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
        x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])
        return inter / (area(a) + area(b) - inter + 1e-9)

    def recall(self, clean, degraded, iou_thr: float = 0.5) -> float:
        bc, cc = self._detect(clean)
        if len(bc) == 0:
            return float("nan")
        bd, cd = self._detect(degraded)
        hit = 0
        for box, cls in zip(bc, cc):
            same = bd[cd == cls]
            if len(same) and self._iou(box, same).max() >= iou_thr:
                hit += 1
        return hit / len(bc)
