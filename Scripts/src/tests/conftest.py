"""テストで共有するデータと、APIのクライアント。"""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ..api import create_app
from ..dataset import make_synthetic_frame


@pytest.fixture(scope="session")
def demo_split() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """60行の学習データと10行のテストデータ。"""
    X, y = make_synthetic_frame(70, 8, seed=0)
    X = X.astype("float64")
    X_train = X.iloc[:60].reset_index(drop=True)
    y_train = y.iloc[:60].reset_index(drop=True)
    X_test = X.iloc[60:].reset_index(drop=True)
    return X_train, y_train, X_test


@pytest.fixture(scope="session")
def client():
    """アプリを起動する。重みの読み込みは1回。"""
    with TestClient(create_app()) as test_client:
        yield test_client
