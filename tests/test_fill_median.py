"""fill_median should copy the frame and skip all-NA numeric columns."""
import pandas as pd

from src.preprocessing.data_loader import handle_missing_values


def test_fill_median_does_not_mutate_the_caller_and_fills_numeric_gaps() -> None:
    original = pd.DataFrame({"count": [1.0, None, 3.0], "state": ["MH", None, "KA"]})
    snapshot = original.copy()

    filled = handle_missing_values(original, strategy="fill_median")

    pd.testing.assert_frame_equal(original, snapshot)
    assert filled.loc[1, "count"] == 2.0
    assert pd.isna(filled.loc[1, "state"])


def test_fill_median_skips_all_na_numeric_columns() -> None:
    frame = pd.DataFrame({"count": [1.0, None], "empty": [None, None]})
    filled = handle_missing_values(frame, strategy="fill_median")
    assert filled.loc[1, "count"] == 1.0
    assert filled["empty"].isna().all()
    assert frame["count"].isna().sum() == 1


def test_fill_median_promotes_only_integer_columns_needing_fractional_values() -> None:
    frame = pd.DataFrame({
        "signed": pd.Series([1, None, 2], dtype="Int64"),
        "unsigned": pd.Series([0, 3, None], dtype="UInt32"),
        "integral": pd.Series([1, None, 3], dtype="Int64"),
        "empty": pd.Series([None, None, None], dtype="Int64"),
    })
    snapshot = frame.copy()

    filled = handle_missing_values(frame, strategy="fill_median")

    pd.testing.assert_frame_equal(frame, snapshot)
    expected = pd.DataFrame({
        "signed": pd.Series([1, 1.5, 2], dtype="Float64"),
        "unsigned": pd.Series([0, 3, 1.5], dtype="Float64"),
        "integral": pd.Series([1, 2, 3], dtype="Int64"),
        "empty": frame["empty"],
    })
    pd.testing.assert_frame_equal(filled, expected)


def test_fill_median_keeps_complete_columns_and_large_integer_values() -> None:
    large = 2**53 + 1
    frame = pd.DataFrame({
        "complete": pd.Series([0, 1, 2, 3], dtype="Int64"),
        "large": pd.Series([large, None, large, large + 1], dtype="UInt64"),
    })
    filled = handle_missing_values(frame, strategy="fill_median")
    pd.testing.assert_series_equal(filled["complete"], frame["complete"])
    assert int(filled.loc[1, "large"]) == large
    assert filled["large"].dtype == frame["large"].dtype


def test_fill_median_preserves_half_units_beyond_float_precision() -> None:
    from fractions import Fraction

    large = 2**63 + 1
    frame = pd.DataFrame({"count": pd.Series([large, None, large + 1], dtype="UInt64")})
    filled = handle_missing_values(frame, strategy="fill_median")
    assert filled["count"].tolist() == [large, Fraction(2 * large + 1, 2), large + 1]
