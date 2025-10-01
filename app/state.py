"""In-process serving state: the active model (hot-swappable), drift detector,
feature store, and rolling buffers for drift windowing and retrain data."""

from __future__ import annotations

import threading
from collections import deque

import numpy as np

from .config import DRIFT_PSI_THRESHOLD, DRIFT_WINDOW, FEATURES
from .drift import DriftDetector
from .feature_store import FeatureStore
from .model import OnnxModel, load_active_model


class ServingState:
    def __init__(self) -> None:
        self.model: OnnxModel | None = None
        self.detector: DriftDetector | None = None
        self.store = FeatureStore()
        self.lock = threading.Lock()
        # rolling window of recent feature vectors for drift monitoring
        self.window: deque[np.ndarray] = deque(maxlen=DRIFT_WINDOW)
        # recent (features, label) for retraining on the current distribution
        self.train_buffer: deque[tuple[np.ndarray, int]] = deque(maxlen=8000)
        self.scored_since_check = 0
        self.retraining = False

    def reload_model(self) -> None:
        m = load_active_model()
        with self.lock:
            self.model = m

    def set_reference(self, reference: dict[str, np.ndarray]) -> None:
        self.detector = DriftDetector(reference, psi_threshold=DRIFT_PSI_THRESHOLD)

    def record(self, feats: np.ndarray, label: int | None) -> None:
        self.window.append(feats)
        if label is not None:
            self.train_buffer.append((feats, int(label)))
        self.scored_since_check += 1

    def window_matrix(self) -> dict[str, np.ndarray]:
        if not self.window:
            return {}
        M = np.vstack(self.window)
        return {f: M[:, i] for i, f in enumerate(FEATURES)}


state = ServingState()
