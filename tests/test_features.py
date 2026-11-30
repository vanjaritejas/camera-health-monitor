import time

import numpy as np

from camhealth.features import N_FEATURES, extract, extract_dict
from tests.helpers import scene


def test_vector_length_and_finite():
    v = extract(scene(0))
    assert v.shape == (N_FEATURES,) and v.dtype == np.float32 and np.isfinite(v).all()


def test_handles_odd_inputs():
    for img in (np.zeros((100, 77), np.uint8), np.full((480, 1280, 3), 255, np.uint8),
                np.random.default_rng(0).integers(0, 255, (50, 60, 4), dtype=np.uint8)):
        v = extract(img)
        assert v.shape == (N_FEATURES,) and np.isfinite(v).all()


def test_named_access():
    d = extract_dict(scene(1))
    assert 0.0 <= d["mean"] <= 1.0 and 0.0 <= d["frac_saturated"] <= 1.0


def test_fast_enough_for_real_time():
    img = scene(2)
    extract(img)
    t0 = time.perf_counter()
    for _ in range(20):
        extract(img)
    ms = (time.perf_counter() - t0) / 20 * 1000
    assert ms < 50, f"feature extraction too slow: {ms:.1f} ms"
