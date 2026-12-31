"""測定の条件。"""

from __future__ import annotations

from dataclasses import dataclass, field

from .common import InferenceParams


@dataclass
class RunConfig:
    name: str
    n_train: int
    n_test: int
    n_features: int
    params: InferenceParams = field(default_factory=InferenceParams)
    #: 測定するスレッド数
    threads: tuple[int, ...] = (2, 4)
    repeats: int = 3
    warmup: int = 1
