"""APIで使うモデルの準備。"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..schemas import InferenceParams, ProbaPredictor


def build_pipeline(params: InferenceParams | None = None) -> ProbaPredictor:
    """分類器を作り、小さい表で1回予測して、重みを読み込む。"""
    from ..model import build_classifier, set_threads

    params = params or InferenceParams()
    set_threads(params.n_jobs)
    estimator = build_classifier(params)
    warm = pd.DataFrame({"a": [0.0, 1.0, 0.0, 1.0], "b": [1.0, 0.0, 1.0, 0.0]})
    estimator.fit(warm, pd.Series([0, 1, 0, 1]))
    estimator.predict_proba(warm.head(2))
    return estimator


def describe(estimator: Any) -> dict[str, Any]:
    """/healthに出力する、重みの名前とパラメーター数。"""
    from ..model import count_parameters

    path = getattr(estimator, "model_path_", None)
    return {
        "checkpoint": None if path is None else str(path).split("/")[-1],
        "n_parameters": count_parameters(estimator),
    }
