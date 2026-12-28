"""Tests for data_quality_report."""
import pandas as pd
import pytest

from src.preprocessing.data_loader import data_quality_report


def test_data_quality_report_handles_an_empty_frame():
    report = data_quality_report(pd.DataFrame(), name="Empty")
    assert report["rows"] == 0
    assert report["columns"] == 0
    assert report["missing_percent"] == 0.0
    assert report["missing_cells"] == 0


IDENTIFIER_DTYPES = ["object", "string", "string[python]", "string[pyarrow]", "category"]


@pytest.mark.parametrize("state_dtype", IDENTIFIER_DTYPES)
@pytest.mark.parametrize("district_dtype", IDENTIFIER_DTYPES)
def test_counts_text_and_categorical_identifiers(state_dtype, district_dtype):
    frame = pd.DataFrame({
        "state": pd.Series(["A", "B"], dtype=state_dtype),
        "district": pd.Series(["North", "South"], dtype=district_dtype),
        "date": pd.to_datetime(["2025-03-05", "2025-03-06"]),
        "age_0_5": [10, 20],
    })

    report = data_quality_report(frame)

    assert report["categorical_columns"] == 2
    assert report["numeric_columns"] == 1
    assert report["datetime_columns"] == 1
