"""TabICLv2に渡す表の前処理。"""

from __future__ import annotations

import pandas as pd


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """数値以外の列をcategory型にする。

    カテゴリーの符号化と、数値の欠損の補完（平均値）はtabiclが行う。
    """
    out = df.copy()
    for column in out.columns:
        if not pd.api.types.is_numeric_dtype(out[column]):
            out[column] = out[column].astype("category")
    return out
