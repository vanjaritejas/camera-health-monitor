"""Turn noisy per-frame assessments into a stable camera status.

Design choices (each one is a safety decision):
  * EMA smoothing removes single-frame noise.
  * Hysteresis stops the status flickering around a threshold.
  * Asymmetric debounce: escalate after a few frames, but require many more
    healthy frames before declaring "all clear". Warning late is the failure
    mode regulators criticise, so the monitor is quick to warn and slow to relax.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np

from .degradations import CAUSES

STATUSES = ("OK", "DEGRADED", "CRITICAL")


@dataclass
class MonitorConfig:
    alpha: float = 0.3            # EMA weight of the newest frame
    degraded_below: float = 70.0  # health threshold for DEGRADED
    critical_below: float = 40.0  # health threshold for CRITICAL
    hysteresis: float = 6.0       # extra margin needed to leave a state
    escalate_frames: int = 3      # consecutive frames needed to escalate
    recover_frames: int = 15      # consecutive frames needed to de-escalate

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "MonitorConfig":
        d = d or {}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class MonitorState:
    frame: int
    status: str
    health: float       # smoothed
    raw_health: float   # this frame
    cause: str          # "clear" when OK, otherwise the smoothed most likely problem
    changed: bool
    previous: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CameraHealthMonitor:
    config: MonitorConfig = field(default_factory=MonitorConfig)
    causes: tuple = CAUSES
    fps: float = 30.0

    def __post_init__(self):
        self.reset()

    def reset(self) -> None:
        self._level = 0
        self._health: Optional[float] = None
        self._probs: Optional[np.ndarray] = None
        self._esc = 0
        self._rec = 0
        self._frame = -1
        self.events: List[dict] = []
        self.history: List[float] = []

    @property
    def status(self) -> str:
        return STATUSES[self._level]

    def _target_level(self, h: float) -> int:
        c = self.config
        crit_thr = c.critical_below + (c.hysteresis if self._level >= 2 else 0.0)
        deg_thr = c.degraded_below + (c.hysteresis if self._level >= 1 else 0.0)
        if h < crit_thr:
            return 2
        if h < deg_thr:
            return 1
        return 0

    def update(self, assessment, frame_idx: Optional[int] = None) -> MonitorState:
        self._frame = self._frame + 1 if frame_idx is None else frame_idx
        a = self.config.alpha
        raw = float(assessment.health)
        p = np.array([assessment.probs.get(c, 0.0) for c in self.causes], np.float64)
        if self._health is None:
            self._health, self._probs = raw, p
        else:
            self._health = a * raw + (1 - a) * self._health
            self._probs = a * p + (1 - a) * self._probs
        self.history.append(self._health)

        prev = self.status
        target = self._target_level(self._health)
        if target > self._level:
            self._esc += 1
            self._rec = 0
            if self._esc >= self.config.escalate_frames:
                self._level, self._esc = target, 0
        elif target < self._level:
            self._rec += 1
            self._esc = 0
            if self._rec >= self.config.recover_frames:
                self._level, self._rec = target, 0
        else:
            self._esc = self._rec = 0

        if self._level == 0:
            cause = "clear"
        else:
            non_clear = [(self._probs[i], c) for i, c in enumerate(self.causes) if c != "clear"]
            cause = max(non_clear)[1]

        changed = self.status != prev
        if changed:
            self.events.append({
                "frame": self._frame,
                "time_s": round(self._frame / self.fps, 3) if self.fps else None,
                "from": prev, "to": self.status, "cause": cause, "health": round(self._health, 1),
            })
        return MonitorState(self._frame, self.status, float(self._health), raw, cause, changed, prev)
