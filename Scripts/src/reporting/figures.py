"""記事に載せる図。"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"font.size": 11, "figure.dpi": 140})


def accuracy_vs_context(
    records: Sequence[dict], out_path: str | Path, title: str
) -> Path:
    """学習データの行数とROC AUCの折れ線グラフ。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    models: dict[str, list[tuple[int, float]]] = {}
    for record in records:
        models.setdefault(record["model"], []).append(
            (record["n_train"], record["roc_auc"])
        )
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for model, points in models.items():
        if len(points) < 2:
            continue
        points.sort()
        ax.plot(
            [p[0] for p in points],
            [p[1] for p in points],
            marker="o",
            label=model,
        )
    ax.set_xscale("log")
    ticks = sorted({p[0] for points in models.values() for p in points})
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("training rows")
    ax.set_ylabel("ROC AUC")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def cpu_scaling(records: Sequence[dict], out_path: str | Path, title: str) -> Path:
    """学習データの行数と、時間、ピークRSSの折れ線グラフ。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    usable = [
        r
        for r in records
        if r.get("seconds_median") is not None
        and r.get("n_features") == 20
        and r.get("n_estimators") == 8
    ]
    usable.sort(key=lambda r: r["n_train"])
    rows = [r["n_train"] for r in usable]
    seconds = [r["seconds_median"] for r in usable]
    memory = [r["peak_rss_mb"] / 1024 for r in usable]

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    axes[0].plot(rows, seconds, marker="o", color="tab:blue")
    axes[0].set_ylabel("median seconds")
    axes[1].plot(rows, memory, marker="s", color="tab:red")
    axes[1].set_ylabel("peak RSS (GB)")
    for ax in axes:
        ax.set_xlabel("training rows")
        ax.set_xticks(rows)
        ax.set_xticklabels([f"{r:,}" for r in rows])
        ax.grid(alpha=0.3)
        ax.set_ylim(bottom=0)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def moons_prediction(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    grid: pd.DataFrame,
    proba: np.ndarray,
    out_path: str | Path,
) -> Path:
    """左に学習データ、右に格子点で予測したクラス1の確率を並べる。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    steps = int(len(grid) ** 0.5)
    shape = (steps, steps)
    xx, yy = (grid[c].to_numpy().reshape(shape) for c in ("x1", "x2"))

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), layout="constrained")
    mesh = axes[1].contourf(
        xx, yy, proba.reshape(shape), levels=np.linspace(0, 1, 11), cmap="RdBu_r"
    )
    axes[1].contour(xx, yy, proba.reshape(shape), levels=[0.5], colors="black")
    for ax in axes:
        for label, color in ((0, "tab:blue"), (1, "tab:red")):
            points = X_train[y_train == label]
            ax.scatter(
                points["x1"], points["x2"], s=16, color=color,
                edgecolor="white", linewidth=0.4, label=f"class {label}",
            )
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
    axes[0].set_title("input: training rows")
    axes[0].legend(loc="upper right")
    axes[1].set_title("output: probability of class 1")
    fig.colorbar(mesh, ax=axes[1])
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def benchmark_io(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    proba: np.ndarray,
    out_path: str | Path,
    n_columns: int = 5,
) -> Path:
    """左に入力の最初の5列の分布、右にテスト行の予測確率の分布を並べる。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), layout="constrained")
    columns = list(X_train.columns[:n_columns])
    for label, color, shift in ((0, "tab:blue", -0.18), (1, "tab:red", 0.18)):
        box = axes[0].boxplot(
            [X_train.loc[y_train == label, c] for c in columns],
            positions=[i + shift for i in range(len(columns))],
            widths=0.3, showfliers=False, patch_artist=True,
            medianprops={"color": "black"},
        )
        for patch in box["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        axes[1].hist(
            proba[(y_test == label).to_numpy()], bins=np.linspace(0, 1, 21),
            color=color, alpha=0.6, label=f"class {label}",
        )
    axes[0].set_xticks(range(len(columns)), columns)
    axes[0].set_ylabel("value")
    axes[0].set_title(f"input: first {n_columns} of {X_train.shape[1]} columns")
    axes[1].set_xlabel("predicted probability of class 1")
    axes[1].set_ylabel("test rows")
    axes[1].set_title("output, colored by true class")
    axes[1].legend()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
