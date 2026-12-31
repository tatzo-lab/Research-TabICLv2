#!/usr/bin/env python3
"""メモリーと推論速度。行数、列数、メンバー数、スレッド数を変えて測定する。

条件ごとに子プロセスを立てる。止まった条件は状態として記録し、残りは続行する。
macOSはメモリーが不足するとスワップを使い、PC全体が重くなる。RSSが上限を超えるか、
空きメモリーが1.5GBを下回るか、スワップが1GB増えたら、その条件を止める。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil
from sklearn.model_selection import train_test_split

from src.dataset import make_synthetic_frame
from src.evaluation import binary_scores, measure
from src.model import fit_predict_proba, set_threads
from src.reporting import benchmark_io, cpu_scaling, markdown_table
from src.schemas import InferenceParams, RunConfig

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "exp"
IMAGES_DIR = ROOT.parent / "docs" / "images"

CONFIGS = [
    RunConfig(name="1,000行×20列", n_train=1000, n_test=250, n_features=20),
    RunConfig(name="2,500行×20列", n_train=2500, n_test=625, n_features=20),
    RunConfig(name="5,000行×20列", n_train=5000, n_test=1250, n_features=20),
    RunConfig(
        name="5,000行×20列",
        n_train=5000,
        n_test=1250,
        n_features=20,
        params=InferenceParams(n_estimators=1),
    ),
    RunConfig(name="5,000行×100列", n_train=5000, n_test=1250, n_features=100, threads=(2,)),
    RunConfig(name="20,000行×20列", n_train=20000, n_test=5000, n_features=20, threads=(2,)),
]

#: 入力と出力を図にする条件（CONFIGSの番号, スレッド数）
REPRESENTATIVE = (0, 2)


def describe(config: RunConfig, threads: int) -> dict[str, object]:
    return {
        "name": config.name,
        "n_train": config.n_train,
        "n_features": config.n_features,
        "n_estimators": config.params.n_estimators,
        "threads": threads,
    }


def run_one(index: int, threads: int) -> dict[str, object]:
    """1条件を測定する。代表条件なら、入力と出力の図も書き出す。"""
    config = CONFIGS[index]
    config.params.n_jobs = threads
    set_threads(threads)
    X, y = make_synthetic_frame(config.n_train + config.n_test, config.n_features, seed=0)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.n_test, random_state=0, stratify=y
    )
    stats = measure(
        lambda: fit_predict_proba(X_train, y_train, X_test, config.params),
        repeats=config.repeats,
        warmup=config.warmup,
    )
    proba = stats["result"][0]
    if (index, threads) == REPRESENTATIVE:
        benchmark_io(
            X_train, y_train, y_test, proba[:, 1], IMAGES_DIR / "benchmark_io.png"
        )
    return {
        **describe(config, threads),
        "seconds_median": round(stats["seconds_median"], 2),
        "seconds_all": [round(s, 2) for s in stats["seconds_all"]],
        "peak_rss_mb": round(stats["peak_rss_mb"]),
        "accuracy": round(binary_scores(y_test.to_numpy(), proba)["accuracy"], 4),
        "status": "完了",
    }


def run_child(command: list[str], max_memory_gb: float) -> tuple[int, str, dict]:
    """1条件を子プロセスで実行し、終了コード、標準出力、止めた時点の値を出力する。"""
    stopped: dict[str, object] = {}
    swap_before = psutil.swap_memory().used
    with tempfile.TemporaryFile("w+") as out:
        child = subprocess.Popen(
            command, stdout=out, cwd=str(ROOT), text=True
        )
        process = psutil.Process(child.pid)
        start = time.perf_counter()
        while child.poll() is None:
            time.sleep(0.25)
            try:
                rss_gb = process.memory_info().rss / 1024**3
            except psutil.Error:
                continue
            free_gb = psutil.virtual_memory().available / 1024**3
            swap_gb = (psutil.swap_memory().used - swap_before) / 1024**3
            if rss_gb > max_memory_gb or free_gb < 1.5 or swap_gb > 1.0:
                child.kill()
                child.wait()
                stopped = {
                    "stopped_rss_gb": round(rss_gb, 2),
                    "stopped_available_gb": round(free_gb, 2),
                    "stopped_swap_growth_gb": round(swap_gb, 2),
                    "stopped_after_seconds": round(time.perf_counter() - start, 1),
                }
        out.seek(0)
        return child.returncode, out.read(), stopped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, nargs=2, default=None, help="子プロセス用。条件の番号とスレッド数")
    parser.add_argument("--max-memory-gb", type=float, default=10, help="RSSの上限（GB）")
    args = parser.parse_args()

    if args.run is not None:
        print(json.dumps(run_one(*args.run), ensure_ascii=False))
        return

    rows: list[dict[str, object]] = []
    for index, config in enumerate(CONFIGS):
        for threads in config.threads:
            returncode, stdout, stopped = run_child(
                [sys.executable, str(ROOT / "benchmark.py"), "--run", str(index), str(threads)],
                args.max_memory_gb,
            )
            payload = [line for line in stdout.splitlines() if line.startswith("{")]
            if returncode == 0 and payload:
                record = json.loads(payload[-1])
            else:
                record = {
                    **describe(config, threads),
                    "seconds_median": None,
                    "peak_rss_mb": None,
                    "status": "自動停止" if stopped else f"異常終了（{returncode}）",
                    **stopped,
                }
            print(json.dumps(record, ensure_ascii=False), flush=True)
            rows.append(record)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "benchmark.json").write_text(
        json.dumps({"runs": rows}, indent=2, ensure_ascii=False)
    )
    table = markdown_table(
        ["条件", "メンバー", "スレッド", "時間", "ピークRSS"],
        [
            [
                r["name"],
                r["n_estimators"],
                r["threads"],
                r["status"] if r["seconds_median"] is None else f"{r['seconds_median']:.1f}秒",
                r["status"] if r["peak_rss_mb"] is None else f"{r['peak_rss_mb']:,}MB",
            ]
            for r in rows
        ],
    )
    (OUT_DIR / "benchmark.md").write_text(table + "\n")
    cpu_scaling(
        [r for r in rows if r["threads"] == 2],
        IMAGES_DIR / "cpu_scaling.png",
        "TabICLv2 on 2 CPU threads (20 columns, 8 members)",
    )
    print(table)


if __name__ == "__main__":
    main()
