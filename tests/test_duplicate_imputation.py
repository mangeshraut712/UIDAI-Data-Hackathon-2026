"""Repeated labels in joined data must not couple unrelated observations."""

from fractions import Fraction

import pandas as pd
import pytest

from src.preprocessing.data_loader import handle_missing_values


@pytest.mark.parametrize("strategy", ["fill_median", "fill_mode"])
def test_repeated_labels_match_independent_columns(strategy):
    start = 2**63 + 1
    frame = pd.concat([
        pd.Series([start, None, start + 1], dtype="UInt64"),
        pd.Series(["Goa", None, "Goa"], dtype="category"),
        pd.Series([None, 13, 13], dtype="Int64"),
        pd.Series([None] * 3, dtype="Float64"),
        pd.Series([True, None, True], dtype="boolean"),
    ], axis=1)
    frame.columns = pd.Index(["source", "source", "count", "count", "source"], name="field")
    frame.index = [7, 7, 4]
    before = frame.copy()
    result = handle_missing_values(frame, strategy)
    expected = before.copy()
    if strategy == "fill_median":
        expected.isetitem(0, pd.Series([start, Fraction(2 * start + 1, 2), start + 1],
                                        index=frame.index, dtype=object))
    else:
        expected.isetitem(0, before.iloc[:, 0].fillna(start))
        expected.isetitem(1, before.iloc[:, 1].fillna("Goa"))
        expected.isetitem(4, before.iloc[:, 4].fillna(True))
    expected.isetitem(2, before.iloc[:, 2].fillna(13))
    pd.testing.assert_frame_equal(result, expected)
    pd.testing.assert_frame_equal(frame, before)
