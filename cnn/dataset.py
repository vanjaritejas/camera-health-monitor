"""On-the-fly synthetic degradation dataset for PyTorch.

Reuses exactly the same synthesis chain as the feature model, so both models
are trained and evaluated on identical data distributions.
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset

from camhealth.data import render_sample, sample_spec
from camhealth.degradations import CAUSE_TO_IDX
from camhealth.onnx_backend import preprocess


class SyntheticDegradationDataset(Dataset):
    def __init__(self, bases, n: int, seed: int, severity_range=(0.15, 1.0),
                 width: int = 256, height: int = 192, fresh_each_epoch: bool = False):
        self.bases = bases
        self.specs = sample_spec(n, seed, severity_range)
        self.width, self.height = width, height
        self.fresh = fresh_each_epoch
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Call before building each epoch's DataLoader iterator to get new degradations."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, i: int):
        cause, sev, seed = self.specs[i]
        if self.fresh:
            seed += 7_777_777 * self.epoch
        img = render_sample(self.bases, cause, sev, seed, out_w=320)
        x = torch.from_numpy(preprocess(img, self.width, self.height)[0])
        return x, CAUSE_TO_IDX[cause], torch.tensor(sev, dtype=torch.float32)
