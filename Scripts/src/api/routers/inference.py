"""モデルによる予測。"""

from __future__ import annotations

import time

import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from ...model import predict_with
from ...schemas import InferRequest, InferResponse

router = APIRouter()


@router.post("/infer", response_model=InferResponse)
def infer(payload: InferRequest, request: Request) -> InferResponse:
    if len(payload.train_rows) != len(payload.train_labels):
        raise HTTPException(
            status_code=422, detail="train_rows and train_labels differ in length"
        )
    if not payload.test_rows:
        raise HTTPException(status_code=422, detail="test_rows is empty")

    estimator = request.app.state.estimator
    if payload.n_estimators != estimator.n_estimators:
        estimator.n_estimators = payload.n_estimators

    X_train = pd.DataFrame(payload.train_rows)
    X_test = pd.DataFrame(payload.test_rows)[X_train.columns]
    start = time.perf_counter()
    proba = predict_with(estimator, X_train, pd.Series(payload.train_labels), X_test)
    seconds = time.perf_counter() - start
    return InferResponse(
        classes=[int(c) for c in estimator.classes_],
        probabilities=[[float(p) for p in row] for row in proba],
        n_train=int(len(X_train)),
        n_test=int(len(X_test)),
        seconds=round(seconds, 3),
    )
