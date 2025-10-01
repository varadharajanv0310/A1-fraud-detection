"""Train a fraud classifier, export to ONNX, and manage the versioned registry.

ONNX + onnxruntime give sub-millisecond inference, which is what lets /score
stay well under the 50ms p99 budget.
"""

from __future__ import annotations

import os

import numpy as np
import onnxruntime as ort
import pandas as pd
from skl2onnx import to_onnx
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .config import FEATURES, MODEL_STORE
from .db import ModelVersion, SessionLocal


def train_and_export(df: pd.DataFrame, version: int, reason: str = "initial") -> dict:
    os.makedirs(MODEL_STORE, exist_ok=True)
    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df["is_fraud"].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    clf = GradientBoostingClassifier(n_estimators=120, max_depth=3, random_state=0)
    clf.fit(Xtr, ytr)
    auc = float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))

    onx = to_onnx(clf, Xtr[:1], options={id(clf): {"zipmap": False}})
    path = os.path.join(MODEL_STORE, f"model_v{version}.onnx")
    with open(path, "wb") as f:
        f.write(onx.SerializeToString())

    # register + activate
    db = SessionLocal()
    try:
        db.query(ModelVersion).update({ModelVersion.is_active: False})
        db.add(
            ModelVersion(
                version=version,
                auc=auc,
                n_train=len(Xtr),
                artefact_path=path,
                reason=reason,
                is_active=True,
            )
        )
        db.commit()
    finally:
        db.close()
    return {"version": version, "auc": auc, "path": path, "n_train": len(Xtr)}


class OnnxModel:
    """Loaded ONNX session for fast scoring."""

    def __init__(self, path: str, version: int):
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.version = version
        # locate the probability output
        self.prob_output = self.session.get_outputs()[-1].name

    def score(self, features: np.ndarray) -> float:
        x = np.asarray(features, dtype=np.float32).reshape(1, -1)
        out = self.session.run(None, {self.input_name: x})
        probs = out[-1]
        # probs shape (1,2) -> P(fraud); or (1,) for some exporters
        arr = np.asarray(probs)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return float(arr[0, 1])
        return float(arr.reshape(-1)[-1])


def load_active_model() -> OnnxModel | None:
    db = SessionLocal()
    try:
        mv = (
            db.query(ModelVersion)
            .filter(ModelVersion.is_active == True)  # noqa: E712
            .order_by(ModelVersion.version.desc())
            .first()
        )
        if not mv:
            return None
        return OnnxModel(mv.artefact_path, mv.version)
    finally:
        db.close()


def next_version() -> int:
    db = SessionLocal()
    try:
        mv = db.query(ModelVersion).order_by(ModelVersion.version.desc()).first()
        return (mv.version + 1) if mv else 1
    finally:
        db.close()
