from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.data_loader import handle_missing_values


def test_unknown_strategy_raises() -> None:
    df = pd.DataFrame({"a": [1, np.nan, 3]})
    with pytest.raises(ValueError, match="Unknown missing-value strategy"):
        handle_missing_values(df, strategy="fill_mean")
    # documented strategies still work and do not mutate the caller
    out = handle_missing_values(df, strategy="fill_zero")
    assert out["a"].isna().sum() == 0
    assert df["a"].isna().sum() == 1


@pytest.mark.parametrize("dtype", ["category", "object", "string"])
def test_fill_zero_preserves_unknown_locations_and_dates(dtype):
    frame = pd.DataFrame({
        "district": pd.Series(["Pune", None], dtype=dtype),
        "date": pd.to_datetime(["2025-01-07", None]),
        "elapsed": pd.to_timedelta(["1 day", None]),
        "age_0_5": pd.Series([8, None], dtype="Int64"),
        "rate": [0.25, np.nan],
        "reported": pd.Series([True, None], dtype="boolean"),
    })
    original = frame.copy()
    expected = frame.copy()
    expected.loc[1, ["age_0_5", "rate"]] = 0
    result = handle_missing_values(frame, strategy="fill_zero")
    pd.testing.assert_frame_equal(result, expected)
    pd.testing.assert_frame_equal(frame, original)


def test_fill_zero_keeps_object_typed_counts_unchanged():
    frame = pd.DataFrame({"count": pd.Series([1, None], dtype=object)})
    pd.testing.assert_frame_equal(handle_missing_values(frame, "fill_zero"), frame)
