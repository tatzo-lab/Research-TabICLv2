"""分類器の構築。schemasに依存する。"""

from __future__ import annotations

from typing import Any

import torch

from ..schemas import InferenceParams
from .weights import CHECKPOINT


def build_classifier(params: InferenceParams) -> Any:
    """推論の設定から、TabICLv2の分類器を作る。"""
    from tabicl import TabICLClassifier

    return TabICLClassifier(
        n_estimators=params.n_estimators,
        device=params.device,
        n_jobs=params.n_jobs,
        random_state=params.random_state,
        checkpoint_version=CHECKPOINT,
    )


def count_parameters(estimator: Any) -> int:
    """読み込んだ重みのパラメーター数。fit()のあとに呼ぶ。"""
    module = getattr(estimator, "model_", None)
    if module is None:
        return 0
    return sum(p.numel() for p in module.parameters())


def set_threads(n_jobs: int | None) -> int:
    """PyTorchのスレッド数を固定する。"""
    if n_jobs is not None:
        torch.set_num_threads(n_jobs)
    return torch.get_num_threads()
