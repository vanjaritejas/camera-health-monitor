#!/usr/bin/env python3
"""Run the test suite without pytest:  python tests/run_all.py   (pytest also works)."""
import importlib
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

failed = passed = 0
for path in sorted((ROOT / "tests").glob("test_*.py")):
    mod = importlib.import_module(f"tests.{path.stem}")
    for name in sorted(n for n in dir(mod) if n.startswith("test_")):
        t0 = time.perf_counter()
        try:
            getattr(mod, name)()
            passed += 1
            print(f"PASS {path.stem}::{name} ({time.perf_counter() - t0:.2f}s)")
        except Exception:
            failed += 1
            print(f"FAIL {path.stem}::{name}")
            traceback.print_exc()
print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
