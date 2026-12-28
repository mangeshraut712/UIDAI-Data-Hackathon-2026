from decimal import Decimal, localcontext
from fractions import Fraction

import pandas as pd
import pytest

from src.preprocessing.data_loader import handle_missing_values, save_processed_data


@pytest.mark.parametrize("dtype,left", [
    ("UInt64", 2**64 - 2), ("Int64", -(2**63)), ("UInt64", 2**63 + 1),
])
def test_exact_median_survives_default_export(tmp_path, dtype, left):
    frame = pd.DataFrame({
        "count": pd.Series([left, None, left + 1], dtype=dtype),
        "district": pd.Series(["Pune", "Pune", "Goa"], dtype=object),
        "other": pd.Series([1, 2, 3], dtype="Int64"),
    })
    filled = handle_missing_values(frame, "fill_median")
    original = filled.copy()
    path = tmp_path / "counts.parquet"
    with localcontext() as context:
        context.prec = 5
        save_processed_data(filled, path)
    result = pd.read_parquet(path)
    assert isinstance(result["count"].iloc[1], Decimal)
    assert result["count"].tolist() == [left, Fraction(2 * left + 1, 2), left + 1]
    control = tmp_path / "control.parquet"
    frame.drop(columns="count").to_parquet(control, index=False)
    pd.testing.assert_frame_equal(result.drop(columns="count"), pd.read_parquet(control))
    pd.testing.assert_frame_equal(filled, original)
    assert isinstance(filled["count"].iloc[1], Fraction)


@pytest.mark.parametrize("bad", [Fraction(1, 3), "unknown", 1.25, float("inf")])
def test_unsupported_fraction_column_names_problem(tmp_path, bad):
    frame = pd.DataFrame({"count": [Fraction(3, 2), bad]})
    with pytest.raises(ValueError, match="Unsupported value in column .*count"):
        save_processed_data(frame, tmp_path / "bad.parquet")


@pytest.mark.parametrize(("kind", "ext"), [("csv", "csv"), ("excel", "xlsx")])
def test_non_parquet_exports_keep_native_fraction_behavior(tmp_path, kind, ext):
    frame = pd.DataFrame({"count": [1, Fraction(3, 2), 2]})
    original = frame.copy()
    path = tmp_path / f"out.{ext}"
    save_processed_data(frame, path, format=kind)
    if kind == "csv":
        assert path.read_text().splitlines() == ["count", "1", "3/2", "2"]
    else:
        assert pd.read_excel(path)["count"].tolist() == [1, "3/2", 2]
    pd.testing.assert_frame_equal(frame, original)
    assert isinstance(frame["count"].iloc[1], Fraction)


@pytest.mark.parametrize("missing", [pd.NA, None, float("nan")])
def test_exact_median_with_unfilled_chunk_round_trips(tmp_path, missing):
    left = 2**63 + 1
    partial = pd.DataFrame({"count": pd.Series([left, None, left + 1], dtype="UInt64")})
    empty = pd.DataFrame({"count": pd.Series([missing], dtype="UInt64" if missing is pd.NA else object)})
    combined = pd.concat([handle_missing_values(chunk, "fill_median")
                          for chunk in (partial, empty)])
    before = combined.copy()
    path = tmp_path / "combined.parquet"

    save_processed_data(combined, path)

    result = pd.read_parquet(path)["count"]
    assert result.iloc[:3].tolist() == [left, Fraction(2 * left + 1, 2), left + 1]
    assert result.isna().tolist() == [False, False, False, True]
    pd.testing.assert_frame_equal(combined, before)


@pytest.mark.parametrize("reverse", [False, True])
def test_exact_median_and_float_median_chunks_round_trip(tmp_path, reverse):
    large = 2**63 + 1
    starts = [1, large]
    if reverse:
        starts.reverse()
    chunks = [pd.DataFrame({"count": pd.Series([n, None, n + 1], dtype="UInt64")})
              for n in starts]
    combined = pd.concat([handle_missing_values(chunk, "fill_median") for chunk in chunks])
    original = combined.copy()
    path = tmp_path / "mixed.parquet"
    with localcontext() as context:
        context.prec = 5
        save_processed_data(combined, path)
    expected = [value for n in starts for value in (n, Fraction(2 * n + 1, 2), n + 1)]
    assert pd.read_parquet(path)["count"].tolist() == expected
    pd.testing.assert_frame_equal(combined, original)
