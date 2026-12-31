"""アプリの組み立てと、起動時のモデルの読み込み。"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from ..schemas import InferenceParams
from .deps import build_pipeline
from .routers import data, health, inference, visualize


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.estimator = build_pipeline(
        InferenceParams(n_estimators=8, device="cpu", n_jobs=2)
    )
    yield
    app.state.estimator = None


def create_app() -> FastAPI:
    app = FastAPI(title="TabICLv2 inference", lifespan=lifespan)
    app.include_router(health.router)
    app.include_router(data.router)
    app.include_router(inference.router)
    app.include_router(visualize.router)
    return app


app = create_app()
