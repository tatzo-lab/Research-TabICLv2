from __future__ import annotations

from ..dataset import (
    make_grid_frame,
    make_moons_frame,
    make_synthetic_frame,
    read_csv_text,
)


def test_read_csv_text_turns_blanks_into_missing() -> None:
    frame = read_csv_text("a,b\n1,2\n3,\n")
    assert list(frame.columns) == ["a", "b"]
    assert frame["b"].isna().sum() == 1


def test_make_synthetic_frame_shape_and_determinism() -> None:
    first, labels = make_synthetic_frame(50, 6, seed=1)
    second, _ = make_synthetic_frame(50, 6, seed=1)
    assert first.shape == (50, 6)
    assert len(labels) == 50
    assert first.equals(second)


def test_grid_covers_the_moons() -> None:
    frame, labels = make_moons_frame(50, seed=0)
    grid = make_grid_frame(frame, steps=5)
    assert list(grid.columns) == ["x1", "x2"]
    assert len(grid) == 25
    assert set(labels) == {0, 1}
    assert grid["x1"].min() < frame["x1"].min()
    assert grid["x2"].max() > frame["x2"].max()
