#!/usr/bin/env python3
"""Write synthetic test videos you can upload to the Streamlit app or pass to run_video.py.

  python scripts/make_test_videos.py                 # -> test_videos/0_all_problems.mp4, 1_fog.mp4, ...

Each clip: 1.5 s clear view, 3 s of the problem getting worse, 1.5 s at full strength, then 1.5 s
clear again (to show recovery). 0_all_problems.mp4 plays all six clips back to back.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from camhealth.data import procedural_scenes  # noqa: E402
from camhealth.degradations import DEGRADATIONS  # noqa: E402
from camhealth.sequences import iter_clip  # noqa: E402


def open_writer(path: Path, frame, fps: int):
    size = (frame.shape[1], frame.shape[0])
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, size)  # H.264: plays everywhere
    if not w.isOpened():
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    return w


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "test_videos"))
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    causes = list(DEGRADATIONS)
    scenes = procedural_scenes(len(causes) + 1, seed=2026)
    sec = lambda s: int(round(s * args.fps))  # noqa: E731
    tour = None
    for i, cause in enumerate(causes):
        frames = [f for f, _, _ in iter_clip(scenes[i], cause, seed=900 + i, n_clean=sec(1.5), n_ramp=sec(3),
                                             n_hold=sec(1.5), out_w=args.width)]
        frames += [f for f, _, _ in iter_clip(scenes[i], "clear", seed=950 + i, n_clean=sec(1.5), n_ramp=0,
                                              n_hold=0, out_w=args.width)]
        single = open_writer(out / f"{i + 1}_{cause}.mp4", frames[0], args.fps)
        tour = tour or open_writer(out / "0_all_problems.mp4", frames[0], args.fps)
        for f in frames:
            single.write(f)
            tour.write(f)
        single.release()
        print(f"wrote {out / f'{i + 1}_{cause}.mp4'}")
    tour.release()
    print(f"wrote {out / '0_all_problems.mp4'}")


if __name__ == "__main__":
    main()
