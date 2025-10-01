"""Rolling-window drift detection via PSI (Population Stability Index) and KS.

PSI compares a feature's distribution in a recent window against a reference
(training) distribution. PSI > 0.2 is the conventional "significant shift"
threshold. We also expose KS for completeness.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two samples of a feature."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    # quantile bin edges from the reference distribution
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_frac = ref_counts / max(ref_counts.sum(), 1)
    cur_frac = cur_counts / max(cur_counts.sum(), 1)
    # avoid log(0)
    eps = 1e-6
    ref_frac = np.clip(ref_frac, eps, None)
    cur_frac = np.clip(cur_frac, eps, None)
    return float(np.sum((cur_frac - ref_frac) * np.log(cur_frac / ref_frac)))


def ks_statistic(reference: np.ndarray, current: np.ndarray) -> float:
    return float(stats.ks_2samp(reference, current).statistic)


class DriftDetector:
    """Holds the reference (training) feature distributions and scores a window."""

    def __init__(self, reference: dict[str, np.ndarray], psi_threshold: float = 0.2):
        self.reference = {k: np.asarray(v, dtype=float) for k, v in reference.items()}
        self.psi_threshold = psi_threshold

    def evaluate_window(self, window: dict[str, np.ndarray]) -> list[dict]:
        reports = []
        for feature, ref in self.reference.items():
            cur = window.get(feature)
            if cur is None or len(cur) < 10:
                continue
            p = psi(ref, cur)
            reports.append(
                {
                    "feature": feature,
                    "statistic": p,
                    "ks": ks_statistic(ref, cur),
                    "flagged": p > self.psi_threshold,
                }
            )
        return reports
