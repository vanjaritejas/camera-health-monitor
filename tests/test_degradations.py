import numpy as np

from camhealth.degradations import CAUSES, DEGRADATIONS, apply_degradation, make_sample
from camhealth.features import FEATURE_NAMES, extract
from tests.helpers import scene

IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}


def test_shapes_and_dtype_preserved():
    img = scene(1)
    for c in CAUSES:
        for s in (0.0, 0.5, 1.0):
            out = make_sample(img, c, s, seed=3)
            assert out.shape == img.shape and out.dtype == np.uint8


def test_clear_is_identity():
    img = scene(2)
    assert np.array_equal(apply_degradation(img, "clear", 0.9), img)
    assert np.array_equal(apply_degradation(img, "fog", 0.0), img)


def test_deterministic_with_seed():
    img = scene(3)
    for c in DEGRADATIONS:
        a = apply_degradation(img, c, 0.6, seed=11, t=4)
        b = apply_degradation(img, c, 0.6, seed=11, t=4)
        assert np.array_equal(a, b), c


def test_layout_stable_across_frames_for_static_problems():
    img = scene(4)
    for c in ("fog", "glare", "soiling", "blur"):
        assert np.array_equal(apply_degradation(img, c, 0.5, seed=5, t=0), apply_degradation(img, c, 0.5, seed=5, t=9)), c


def _feature(c, s, name, img):
    return float(extract(apply_degradation(img, c, s, seed=7))[IDX[name]])


def test_severity_moves_the_physical_symptom():
    img = scene(5)
    checks = [("fog", "dark_channel_mean", +1), ("blur", "log_lap_var", -1),
              ("low_light", "mean", -1), ("glare", "frac_saturated", +1)]
    for cause, name, sign in checks:
        vals = [_feature(cause, s, name, img) for s in (0.0, 0.35, 0.7, 1.0)]
        diffs = np.diff(vals) * sign
        assert np.all(diffs > 0), (cause, name, vals)


def test_unknown_cause_rejected():
    try:
        apply_degradation(scene(0), "volcano", 0.5)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_same_severity_looks_the_same_at_any_resolution():
    """Regression test: degradations used to be defined in pixels, so a 50% blur
    almost vanished on HD frames once the monitor downsized them to 320 px."""
    import cv2

    base = scene(6)
    key = {"fog": "dark_channel_mean", "glare": "frac_saturated", "soiling": "cell_sharp_min",
           "low_light": "mean", "blur": "log_lap_var"}
    for cause, name in key.items():
        vals = []
        for w in (320, 1280):
            img = cv2.resize(base, (w, int(w * base.shape[0] / base.shape[1])), interpolation=cv2.INTER_CUBIC)
            vals.append(float(extract(apply_degradation(img, cause, 0.5, seed=7))[IDX[name]]))
        tol = 0.6 if name in ("cell_sharp_min", "log_lap_var") else 0.02
        assert abs(vals[0] - vals[1]) < tol, (cause, name, vals)
