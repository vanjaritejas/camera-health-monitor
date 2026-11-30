#!/usr/bin/env python3
"""Train the CNN (MobileNetV3-Small) on synthetic degradations of clean images.

  python cnn/train_cnn.py --set data.images=data/bdd_clean --epochs 15 --batch 64 --workers 8

Then export:  python cnn/export_onnx.py --checkpoint models/cnn.pt --out models/cnn.onnx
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
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from camhealth.config import load_config  # noqa: E402
from camhealth.data import bases_from_config  # noqa: E402
from camhealth.degradations import CAUSES  # noqa: E402
from cnn.dataset import SyntheticDegradationDataset  # noqa: E402
from cnn.model import CamHealthNet  # noqa: E402


def make_scaler(device_type: str, enabled: bool):
    try:
        return torch.amp.GradScaler(device_type, enabled=enabled)
    except (AttributeError, TypeError):  # older PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total, abs_err = 0, 0, 0.0
    for x, y, s in loader:
        x, y, s = x.to(device), y.to(device), s.to(device)
        logits, sev = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        abs_err += (sev.float() - s).abs().sum().item()
        total += y.numel()
    return {"cause_accuracy": correct / total, "severity_mae": abs_err / total}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=None, help="samples per epoch (default: 2 x data.n_train)")
    ap.add_argument("--severity-weight", type=float, default=2.0)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=str(ROOT / "models" / "cnn.pt"))
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    d = cfg["data"]
    device = torch.device(("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    use_amp = device.type == "cuda"
    torch.manual_seed(d["seed"])

    bases_tr, bases_va, source = bases_from_config(cfg)
    sev_range = tuple(d["severity_range"])
    ds_tr = SyntheticDegradationDataset(bases_tr, args.n_train or 2 * d["n_train"], d["seed"], sev_range, fresh_each_epoch=True)
    ds_va = SyntheticDegradationDataset(bases_va, d["n_val"], d["seed"] + 1, sev_range)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=args.workers)

    model = CamHealthNet(len(CAUSES), pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(ds_tr) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    scaler = make_scaler("cuda", use_amp)  # no-op when AMP is off

    best, history = -1e9, []
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    print(f"device={device} amp={use_amp} train={len(ds_tr)}/epoch val={len(ds_va)} source={source}")
    for epoch in range(args.epochs):
        ds_tr.set_epoch(epoch)
        dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for x, y, s in dl_tr:
            x, y, s = x.to(device, non_blocking=True), y.to(device), s.to(device)
            with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=torch.float16, enabled=use_amp):
                logits, sev = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=0.05) + \
                    args.severity_weight * F.smooth_l1_loss(sev.float(), s, beta=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * y.numel()
            n += y.numel()
        val = evaluate(model, dl_va, device)
        score = val["cause_accuracy"] - val["severity_mae"]
        history.append({"epoch": epoch + 1, "train_loss": run_loss / n, **val})
        print(f"epoch {epoch + 1:2d}/{args.epochs}  loss {run_loss / n:.4f}  val acc {val['cause_accuracy']:.3f}  "
              f"val sev MAE {val['severity_mae']:.3f}  ({time.time() - t0:.0f}s)")
        if score > best:
            best = score
            torch.save({"state_dict": model.state_dict(), "causes": list(CAUSES), "input_size": [256, 192],
                        "epoch": epoch + 1, "val": val, "data_source": source}, args.out)
    Path(args.out).with_suffix(".history.json").write_text(json.dumps(history, indent=2))
    print(f"Best checkpoint saved to {args.out}")


if __name__ == "__main__":
    main()
