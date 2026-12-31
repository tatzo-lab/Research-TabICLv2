#!/usr/bin/env python3
"""動作実験。受講記録（OULAD）で学習データの行数を変え、勾配ブースティング木と比較する。

結果は1条件ごとにexp/real_data.jsonlへ追記する。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

from src.dataset import load_course_frame
from src.evaluation import binary_scores
from src.model import fit_predict_proba, prepare_frame, set_threads
from src.reporting import accuracy_vs_context, markdown_table
from src.schemas import InferenceParams

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "exp"
#: 図の凡例に使う名前
FIGURE_LABELS = {
    "TabICLv2（8メンバー）": "TabICLv2 (8 members)",
    "HistGBDT": "HistGBDT (default)",
}
CONTEXT_SIZES = [200, 1000, 5000]
TEST_ROWS = 1500


def run_tabicl(X_train, y_train, X_test, y_test, n_estimators: int) -> dict[str, float]:
    params = InferenceParams(n_estimators=n_estimators, n_jobs=2)
    start = time.perf_counter()
    proba, _ = fit_predict_proba(X_train, y_train, X_test, params)
    elapsed = time.perf_counter() - start
    return {**binary_scores(y_test.to_numpy(), proba), "seconds": elapsed}


def run_gbdt(X_train, y_train, X_test, y_test) -> dict[str, float]:
    model = HistGradientBoostingClassifier(
        categorical_features="from_dtype", random_state=0
    )
    start = time.perf_counter()
    model.fit(prepare_frame(X_train), y_train)
    proba = model.predict_proba(prepare_frame(X_test))
    elapsed = time.perf_counter() - start
    return {**binary_scores(y_test.to_numpy(), proba), "seconds": elapsed}


def append(path: Path, record: dict[str, object]) -> None:
    print(json.dumps(record, ensure_ascii=False), flush=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    threads = set_threads(2)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "real_data.jsonl"
    log_path.unlink(missing_ok=True)

    X, y = load_course_frame()
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=TEST_ROWS, random_state=0, stratify=y
    )
    profile = {
        "record": "profile",
        "rows": int(len(X)),
        "features": int(X.shape[1]),
        "categorical_features": int(
            sum(not pd.api.types.is_numeric_dtype(X[c]) for c in X.columns)
        ),
        "missing_cells": {c: int(n) for c, n in X.isna().sum().items() if n},
        "positive_rate": round(float(y.mean()), 4),
        "torch_threads": threads,
    }
    append(log_path, profile)
    X_test.head(3).assign(label=y_test.head(3)).to_csv(OUT_DIR / "real_data_sample.csv", index=False)

    rows = []
    for size in CONTEXT_SIZES:
        X_train, _, y_train, _ = train_test_split(
            X_train_full,
            y_train_full,
            train_size=size,
            random_state=0,
            stratify=y_train_full,
        )
        runners = [
            ("TabICLv2（8メンバー）", lambda a, b, c, d: run_tabicl(a, b, c, d, 8)),
            ("HistGBDT", run_gbdt),
        ]
        if size == CONTEXT_SIZES[-1]:
            runners.append(
                ("TabICLv2（1メンバー）", lambda a, b, c, d: run_tabicl(a, b, c, d, 1))
            )
        for label, runner in runners:
            scores = runner(X_train, y_train, X_test, y_test)
            record = {
                "record": "run",
                "model": label,
                "n_train": int(len(X_train)),
                **{k: round(v, 4) for k, v in scores.items()},
            }
            append(log_path, record)
            rows.append(record)

    (OUT_DIR / "real_data.json").write_text(
        json.dumps({"profile": profile, "runs": rows}, indent=2, ensure_ascii=False)
    )
    table = markdown_table(
        ["学習データ", "モデル", "ROC AUC", "正解率", "log loss", "時間"],
        [
            [
                f"{r['n_train']:,}行",
                r["model"],
                f"{r['roc_auc']:.4f}",
                f"{r['accuracy']:.4f}",
                f"{r['log_loss']:.4f}",
                f"{r['seconds']:.1f}秒",
            ]
            for r in rows
        ],
    )
    (OUT_DIR / "real_data.md").write_text(table + "\n")
    accuracy_vs_context(
        [
            {**r, "model": FIGURE_LABELS[r["model"]]}
            for r in rows
            if r["model"] in FIGURE_LABELS
        ],
        ROOT.parent / "docs" / "images" / "auc_vs_context.png",
        "OULAD: ROC AUC vs training rows",
    )
    print(table)


if __name__ == "__main__":
    main()
