"""入力データの取得と作成。"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_moons

COURSE_URL = (
    "https://archive.ics.uci.edu/static/public/349/"
    "open+university+learning+analytics+dataset.zip"
)
#: 受講記録のzipの保存先
CACHE_DIR = Path(__file__).resolve().parents[2] / "exp" / "cache"
#: 予測に使う情報の期限（開講からの日数）
CUTOFF_DAY = 30


def read_csv_text(text: str) -> pd.DataFrame:
    """CSVの文字列を表にする。空のセルは欠損にする。"""
    return pd.read_csv(io.StringIO(text))


def make_moons_frame(n_rows: int = 200, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """三日月形の2クラスを、ノイズを加えて作る。列はx1とx2の2つ。"""
    X, y = make_moons(n_samples=n_rows, noise=0.2, random_state=seed)
    return pd.DataFrame(X, columns=["x1", "x2"]), pd.Series(y)


def make_grid_frame(frame: pd.DataFrame, steps: int = 40) -> pd.DataFrame:
    """2列の表の範囲を、steps×stepsの格子点にする。"""
    axes = [
        np.linspace(frame[c].min() - 0.3, frame[c].max() + 0.3, steps)
        for c in frame.columns
    ]
    xx, yy = np.meshgrid(*axes)
    return pd.DataFrame({"x1": xx.ravel(), "x2": yy.ravel()})


def download_course_zip(cache_dir: str | Path = CACHE_DIR) -> Path:
    """OULADのzip（CC BY 4.0、約46MB）を取得する。取得済みならそのまま使う。"""
    cached = Path(cache_dir) / "oulad.zip"
    if not cached.exists():
        cached.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(COURSE_URL, timeout=300) as response:
            cached.write_bytes(response.read())
    return cached


def load_course_frame(cache_dir: str | Path = CACHE_DIR) -> tuple[pd.DataFrame, pd.Series]:
    """受講30日目に在籍する学生の表と、不合格・途中離脱のラベル（1）を作る。

    1人1行で、列は30日目までに分かる情報に限る。
    """
    with zipfile.ZipFile(download_course_zip(cache_dir)) as archive:
        info, registration, assessments, submissions = (
            pd.read_csv(archive.open(f"{name}.csv"), na_values="?")
            for name in (
                "studentInfo",
                "studentRegistration",
                "assessments",
                "studentAssessment",
            )
        )

    keys = ["code_module", "code_presentation", "id_student"]
    early = submissions[
        (submissions["date_submitted"] <= CUTOFF_DAY) & (submissions["is_banked"] == 0)
    ].merge(assessments[["id_assessment", *keys[:2]]], on="id_assessment")
    early = early.groupby(keys)["score"].agg(early_score="mean", early_submissions="size")
    df = info.merge(registration, on=keys).merge(early.reset_index(), on=keys, how="left")
    df["early_submissions"] = df["early_submissions"].fillna(0)

    left = df.pop("date_unregistration")
    df = df[left.isna() | (left > CUTOFF_DAY)]
    df = df.sort_values(keys).drop_duplicates("id_student").reset_index(drop=True)
    y = df.pop("final_result").isin(["Fail", "Withdrawn"]).astype(int)
    return df.drop(columns=["id_student"]), y


def make_synthetic_frame(
    n_rows: int, n_features: int, seed: int = 0
) -> tuple[pd.DataFrame, pd.Series]:
    """行数と列数を指定して、2クラスの数値の表を作る。"""
    X, y = make_classification(
        n_samples=n_rows,
        n_features=n_features,
        n_informative=max(2, n_features // 2),
        n_redundant=0,
        random_state=seed,
    )
    columns = [f"f{i}" for i in range(n_features)]
    return pd.DataFrame(X.astype(np.float32), columns=columns), pd.Series(y)
