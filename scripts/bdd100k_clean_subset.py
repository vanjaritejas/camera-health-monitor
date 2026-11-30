#!/usr/bin/env python3
"""Select clear-weather daytime images from BDD100K to use as clean base images.

  python scripts/bdd100k_clean_subset.py \
      --labels bdd100k/labels/bdd100k_labels_images_train.json \
      --images bdd100k/images/100k/train --out data/bdd_clean --limit 5000

Works with the classic image-label JSON (a list of frames with "name" and
"attributes": {"weather", "timeofday"}). Symlinks by default; use --copy on Windows.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--weather", default="clear")
    ap.add_argument("--timeofday", default="daytime")
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    with open(args.labels) as fh:
        frames = json.load(fh)
    if isinstance(frames, dict):  # some releases wrap the list
        frames = frames.get("frames") or frames.get("images") or list(frames.values())[0]
    keep = [f["name"] for f in frames
            if f.get("attributes", {}).get("weather") == args.weather
            and f.get("attributes", {}).get("timeofday") == args.timeofday]
    random.Random(args.seed).shuffle(keep)
    keep = keep[: args.limit]
    src, out = Path(args.images), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for name in keep:
        p = src / name
        if not p.exists():
            continue
        dst = out / p.name
        if dst.exists():
            n += 1
            continue
        if args.copy:
            shutil.copy2(p, dst)
        else:
            dst.symlink_to(p.resolve())
        n += 1
    print(f"{len(keep)} frames matched weather={args.weather} timeofday={args.timeofday}; {n} placed in {out}")


if __name__ == "__main__":
    main()
