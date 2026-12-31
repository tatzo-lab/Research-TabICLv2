"""全層で使う型。"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, Field


class InferenceParams(BaseModel):
    """推論の設定。実験コードとAPIで同じ型を使う。"""

    n_estimators: int = Field(default=8, ge=1, description="アンサンブルのメンバー数")
    device: str = Field(default="cpu", description="PyTorchのデバイス")
    n_jobs: int | None = Field(default=None, description="CPUのスレッド数")
    random_state: int = 42


@runtime_checkable
class ProbaPredictor(Protocol):
    """分類器に必要なメソッド。"""

    def fit(self, X: Any, y: Any) -> Any: ...

    def predict_proba(self, X: Any) -> np.ndarray: ...
