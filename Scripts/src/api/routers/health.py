from __future__ import annotations

import torch
from fastapi import APIRouter, Request

from ...schemas import HealthResponse
from ..deps import describe

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    estimator = request.app.state.estimator
    facts = describe(estimator)
    return HealthResponse(
        status="ok" if facts["n_parameters"] > 0 else "model not loaded",
        checkpoint=facts["checkpoint"],
        n_parameters=facts["n_parameters"],
        torch_threads=torch.get_num_threads(),
    )
