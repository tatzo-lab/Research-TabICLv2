"""推論の実行。schemasとmodelに依存する。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..schemas import InferenceParams
from .network import build_classifier
from .preprocess import prepare_frame


def predict_with(
    estimator: object,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
) -> np.ndarray:
    """作成済みの分類器で、1回予測する。

    fit()は正解の分かっている行を読み込む。重みは変わらない。確率はpredict_proba()で計算する。
    """
    estimator.fit(prepare_frame(X_train), y_train)
    return estimator.predict_proba(prepare_frame(X_test))


def fit_predict_proba(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    params: InferenceParams,
) -> tuple[np.ndarray, object]:
    """分類器を作り、予測した確率と分類器を出力する。"""
    estimator = build_classifier(params)
    return predict_with(estimator, X_train, y_train, X_test), estimator
