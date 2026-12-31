"""APIの入出力の型。実験コードの型とは分けて管理する。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class NormalizeRequest(BaseModel):
    csv: str = Field(description="CSVの文字列。1行目は列名")


class NormalizeResponse(BaseModel):
    columns: list[str]
    n_rows: int
    rows: list[dict[str, Any]]


class PreprocessRequest(BaseModel):
    rows: list[dict[str, Any]]


class PreprocessResponse(BaseModel):
    dtypes: dict[str, str]
    categorical_columns: list[str]
    missing_cells: int
    rows: list[dict[str, Any]]


class InferRequest(BaseModel):
    train_rows: list[dict[str, Any]]
    train_labels: list[int]
    test_rows: list[dict[str, Any]]
    n_estimators: int = Field(default=8, ge=1)


class InferResponse(BaseModel):
    classes: list[int]
    probabilities: list[list[float]]
    n_train: int
    n_test: int
    seconds: float


class HealthResponse(BaseModel):
    status: str
    checkpoint: str | None
    n_parameters: int
    torch_threads: int


class VisualizePoint(BaseModel):
    model: str
    n_train: int
    roc_auc: float


class VisualizeRequest(BaseModel):
    points: list[VisualizePoint]
    title: str = "ROC AUC vs context size"
