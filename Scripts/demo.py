#!/usr/bin/env python3
"""動作確認。三日月形の2クラスを学習データにして、格子点の確率を予測する。"""

from __future__ import annotations

import json
import time
from pathlib import Path

from src.dataset import make_grid_frame, make_moons_frame
from src.evaluation import binary_scores
from src.model import count_parameters, fit_predict_proba, set_threads
from src.reporting import moons_prediction
from src.schemas import InferenceParams

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "exp"
IMAGES_DIR = ROOT.parent / "docs" / "images"


def main() -> None:
    threads = set_threads(2)
    params = InferenceParams(n_estimators=8, n_jobs=2)
    X_train, y_train = make_moons_frame(200, seed=0)
    X_test, y_test = make_moons_frame(500, seed=1)

    start = time.perf_counter()
    proba, estimator = fit_predict_proba(X_train, y_train, X_test, params)
    elapsed = time.perf_counter() - start

    grid = make_grid_frame(X_train)
    grid_proba = estimator.predict_proba(grid)[:, 1]
    moons_prediction(X_train, y_train, grid, grid_proba, IMAGES_DIR / "demo_moons.png")

    report = {
        "torch_threads": threads,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "seconds": round(elapsed, 2),
        "n_parameters": count_parameters(estimator),
        **{k: round(v, 4) for k, v in binary_scores(y_test.to_numpy(), proba).items()},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "demo.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
