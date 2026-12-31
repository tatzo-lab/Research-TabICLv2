from __future__ import annotations

import numpy as np
import pandas as pd

from ..model import prepare_frame


def test_non_numeric_columns_become_categories() -> None:
    frame = pd.DataFrame({"plan": ["A", "B", None], "charge": [1.0, 2.0, 3.0]})
    out = prepare_frame(frame)
    assert isinstance(out["plan"].dtype, pd.CategoricalDtype)
    assert pd.api.types.is_numeric_dtype(out["charge"])


def test_numeric_missing_values_are_left_as_nan() -> None:
    frame = pd.DataFrame({"charge": [1.0, np.nan, 3.0]})
    out = prepare_frame(frame)
    assert out["charge"].isna().sum() == 1


def test_input_frame_is_not_mutated() -> None:
    frame = pd.DataFrame({"plan": ["A", "B"]})
    prepare_frame(frame)
    assert not isinstance(frame["plan"].dtype, pd.CategoricalDtype)
