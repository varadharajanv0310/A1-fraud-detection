import numpy as np

from app.drift import DriftDetector, psi


def test_psi_zero_for_identical_distributions():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 5000)
    # same distribution, different sample -> PSI near 0
    y = rng.normal(0, 1, 5000)
    assert psi(x, y) < 0.1


def test_psi_large_for_shifted_distribution():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 5000)
    y = rng.normal(3, 1, 5000)  # +3 sigma shift
    assert psi(x, y) > 0.5  # clearly flags


def test_detector_flags_shifted_feature_only():
    rng = np.random.default_rng(2)
    ref = {"a": rng.normal(0, 1, 4000), "b": rng.normal(5, 2, 4000)}
    window = {
        "a": rng.normal(0, 1, 800),        # stable
        "b": rng.normal(9, 2, 800),        # shifted +2 sigma
    }
    det = DriftDetector(ref, psi_threshold=0.2)
    reports = {r["feature"]: r for r in det.evaluate_window(window)}
    assert not reports["a"]["flagged"]
    assert reports["b"]["flagged"]
