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
