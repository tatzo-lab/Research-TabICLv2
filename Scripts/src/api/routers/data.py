"""CSVの読み込みと前処理。モデルは使わない。"""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter

from ...dataset import read_csv_text
from ...model import prepare_frame
from ...schemas import (
    NormalizeRequest,
    NormalizeResponse,
    PreprocessRequest,
    PreprocessResponse,
)

router = APIRouter()


def _records(frame: pd.DataFrame) -> list[dict]:
    """表をJSONの行にする。欠損はnullにする。"""
    out = frame.copy()
    for column in out.columns:
        if isinstance(out[column].dtype, pd.CategoricalDtype):
            out[column] = out[column].astype("object")
    return out.where(pd.notna(out), None).to_dict(orient="records")


@router.post("/normalize", response_model=NormalizeResponse)
def normalize(payload: NormalizeRequest) -> NormalizeResponse:
    frame = read_csv_text(payload.csv)
    return NormalizeResponse(
        columns=[str(c) for c in frame.columns],
        n_rows=int(len(frame)),
        rows=_records(frame),
    )


@router.post("/preprocess", response_model=PreprocessResponse)
def preprocess(payload: PreprocessRequest) -> PreprocessResponse:
    frame = prepare_frame(pd.DataFrame(payload.rows))
    categorical = [
        str(c)
        for c in frame.columns
        if isinstance(frame[c].dtype, pd.CategoricalDtype)
    ]
    return PreprocessResponse(
        dtypes={str(c): str(frame[c].dtype) for c in frame.columns},
        categorical_columns=categorical,
        missing_cells=int(frame.isna().sum().sum()),
        rows=_records(frame),
    )
