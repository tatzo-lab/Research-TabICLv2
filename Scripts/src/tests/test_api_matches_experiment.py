"""同じ入力で、APIと実験コードの確率が一致することを確認する。"""

from __future__ import annotations

import numpy as np

from ..model import predict_with
from ..schemas import InferenceParams


def test_infer_matches_direct_pipeline_call(client, demo_split) -> None:
    X_train, y_train, X_test = demo_split
    payload = {
        "train_rows": X_train.to_dict(orient="records"),
        "train_labels": [int(v) for v in y_train],
        "test_rows": X_test.to_dict(orient="records"),
        "n_estimators": 1,
    }
    from_api = np.array(client.post("/infer", json=payload).json()["probabilities"])

    from ..api.deps import build_pipeline

    estimator = build_pipeline(
        InferenceParams(n_estimators=1, device="cpu", n_jobs=2, random_state=42)
    )
    direct = predict_with(estimator, X_train, y_train, X_test)

    assert from_api.shape == direct.shape
    assert np.allclose(from_api, direct, atol=1e-6)
