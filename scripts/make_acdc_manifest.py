#!/usr/bin/env python3
"""Build an evaluation manifest from the ACDC dataset (real fog, night, rain, snow).

  python scripts/make_acdc_manifest.py --root ACDC/rgb_anon --out data/acdc_val.csv --split val
  python scripts/evaluate.py --manifest data/acdc_val.csv

ACDC stores each condition in its own folder and provides clear-weather
reference images of the same places in folders whose names end in "_ref".
Mapping: fog -> fog, night -> low_light, rain -> rain, *_ref -> clear.
Snow has no matching class; with --include-snow it is kept as "snow", which
counts as degraded for detection AUROC but is skipped for cause accuracy.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from camhealth.data import IMG_EXTS, write_manifest  # noqa: E402

MAP = {"fog": "fog", "night": "low_light", "rain": "rain", "snow": "snow"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="the rgb_anon folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--include-snow", action="store_true")
    ap.add_argument("--max-per-label", type=int, default=400)
    args = ap.parse_args(argv)

    rows, counts = [], {}
    for p in sorted(Path(args.root).rglob("*")):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        parts = [q.lower() for q in p.relative_to(args.root).parts]
        condition = next((q for q in parts if q in MAP), None)
        split_dir = next((q for q in parts if q.startswith(args.split)), None)
        if condition is None or split_dir is None:
            continue
        label = "clear" if split_dir.endswith("_ref") else MAP[condition]
        if label == "snow" and not args.include_snow:
            continue
        if counts.get(label, 0) >= args.max_per_label:
            continue
        counts[label] = counts.get(label, 0) + 1
        rows.append({"path": p.resolve(), "cause": label, "severity": None})
    if not rows:
        sys.exit(f"No images found under {args.root} for split {args.split!r}. Check the folder layout.")
    write_manifest(rows, args.out)
    print(f"Wrote {len(rows)} rows to {args.out}: {counts}")


if __name__ == "__main__":
    main()
