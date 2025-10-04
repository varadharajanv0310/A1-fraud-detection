import numpy as np

from app.config import FEATURES
from app.data import generate


def test_generate_shape_and_signal():
    df = generate(n=3000, seed=0)
    assert set(FEATURES).issubset(df.columns)
    assert "is_fraud" in df.columns
    # fraud is a minority but present
    rate = df["is_fraud"].mean()
    assert 0.01 < rate < 0.5


def test_drift_generator_shifts_amount():
    base = generate(n=3000, seed=0, drift_sigma=0.0)
    drifted = generate(n=3000, seed=0, drift_sigma=3.0)
    # +3 sigma drift raises mean amount substantially
    assert drifted["amount"].mean() > base["amount"].mean() * 2


def test_model_and_onnx_roundtrip(tmp_path, monkeypatch):
    # train + export + load an ONNX model and confirm scoring is finite in [0,1]
    import app.config as cfg
    import app.model as model_mod
    monkeypatch.setattr(cfg, "MODEL_STORE", str(tmp_path))
    monkeypatch.setattr(model_mod, "MODEL_STORE", str(tmp_path))

    df = generate(n=4000, seed=3)
    # export without DB registration by calling the ONNX path directly
    from skl2onnx import to_onnx
    from sklearn.ensemble import GradientBoostingClassifier

    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df["is_fraud"].to_numpy()
    clf = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=0).fit(X, y)
    onx = to_onnx(clf, X[:1], options={id(clf): {"zipmap": False}})
    path = str(tmp_path / "m.onnx")
    with open(path, "wb") as f:
        f.write(onx.SerializeToString())

    m = model_mod.OnnxModel(path, version=1)
    s = m.score(X[0])
    assert 0.0 <= s <= 1.0
    assert np.isfinite(s)
