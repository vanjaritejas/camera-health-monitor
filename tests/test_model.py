import tempfile
from pathlib import Path

import numpy as np

from camhealth.data import build_feature_set, procedural_scenes
from camhealth.degradations import CAUSES
from camhealth.model import FeatureHealthModel, FeaturePredictor, ThresholdBaseline, load_model, load_predictor
from tests.helpers import scene


def _small_set():
    bases = procedural_scenes(6, seed=1)
    return build_feature_set(bases, 280, seed=3, progress=False)


def test_train_predict_save_load_roundtrip():
    X, y, s = _small_set()
    m = FeatureHealthModel(max_iter=60).fit(X, y, s)
    P, S = m.predict_proba(X), m.predict_severity(X)
    assert P.shape == (len(X), len(CAUSES)) and np.allclose(P.sum(1), 1, atol=1e-6)
    assert S.min() >= 0 and S.max() <= 1
    assert (P.argmax(1) == y).mean() > 0.8  # fits its own training data
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.joblib"
        m.save(p)
        m2 = load_model(p)
        assert np.allclose(m2.predict_proba(X), P) and np.allclose(m2.predict_severity(X), S)
        a = load_predictor(p).assess(scene(9))
        assert 0 <= a.health <= 100 and a.cause in CAUSES and a.likely_problem != "clear"


def test_baseline_fit_and_predict():
    X, y, s = _small_set()
    b = ThresholdBaseline().fit(X, y, s)
    P, S = b.predict_proba(X), b.predict_severity(X)
    assert P.shape == (len(X), len(CAUSES)) and np.allclose(P.sum(1), 1)
    assert S.min() >= 0 and S.max() <= 1
    # calibrated on the 99th percentile of clean images: few clean frames flagged
    assert (S[y == 0] > 0).mean() < 0.2
    a = FeaturePredictor(b).assess(scene(4))
    assert a.cause in CAUSES
