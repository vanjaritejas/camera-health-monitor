#!/usr/bin/env python3
"""Export the trained CNN to ONNX and check it matches PyTorch.

  python cnn/export_onnx.py --checkpoint models/cnn.pt --out models/cnn.onnx
  python scripts/run_video.py --source synthetic:tour --model models/cnn.onnx
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cnn.model import CamHealthNet  # noqa: E402


def load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch < 1.13 has no weights_only
        return torch.load(path, map_location="cpu")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=str(ROOT / "models" / "cnn.pt"))
    ap.add_argument("--out", default=str(ROOT / "models" / "cnn.onnx"))
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args(argv)

    ckpt = load_checkpoint(args.checkpoint)
    causes = ckpt["causes"]
    width, height = ckpt.get("input_size", [256, 192])
    model = CamHealthNet(len(causes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, height, width)
    kwargs = dict(input_names=["image"], output_names=["cause_logits", "severity"],
                  dynamic_axes={"image": {0: "batch"}, "cause_logits": {0: "batch"}, "severity": {0: "batch"}},
                  opset_version=args.opset)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False  # classic exporter: stable output names and dynamic batch
    torch.onnx.export(model, dummy, args.out, **kwargs)

    import onnx

    m = onnx.load(args.out)
    for k, v in {"causes": json.dumps(causes), "input_width": str(width), "input_height": str(height),
                 "producer": "camera-health-monitor"}.items():
        entry = m.metadata_props.add()
        entry.key, entry.value = k, v
    onnx.checker.check_model(m)
    onnx.save(m, args.out)

    import onnxruntime as ort

    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    x = torch.randn(2, 3, height, width)
    with torch.no_grad():
        ref_logits, ref_sev = model(x)
    out_logits, out_sev = sess.run(None, {"image": x.numpy()})
    diff = max(np.abs(out_logits - ref_logits.numpy()).max(), np.abs(out_sev - ref_sev.numpy()).max())
    print(f"Exported {args.out}  (max |onnx - torch| = {diff:.2e})")
    if diff > 1e-3:
        print("Warning: ONNX output differs from PyTorch more than expected.")


if __name__ == "__main__":
    main()
