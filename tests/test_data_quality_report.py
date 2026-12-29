"""Tests for data_quality_report."""
import pandas as pd
import pytest

from src.preprocessing.data_loader import data_quality_report, load_data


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


@pytest.mark.parametrize("arrow", [False, True])
def test_report_distinguishes_timestamps_durations_and_counts(arrow, capsys):
    frame = pd.DataFrame({
        "received": pd.date_range("2025-03-01", periods=2, tz="Asia/Kolkata"),
        "day": pd.date_range("2025-03-01", periods=2),
        "delay": pd.to_timedelta([1, None], unit="h"),
        "total": pd.Series([12, 34], dtype="Int64"),
        "verified": pd.Series([True, False], dtype="boolean"),
    })
    if arrow:
        frame = frame.convert_dtypes(dtype_backend="pyarrow")
    before = frame.copy()
    report = data_quality_report(frame)
    assert report["datetime_columns"] == 2
    assert report["numeric_columns"] == 1
    assert report["timedelta_columns"] == 1
    console = capsys.readouterr().out
    assert "Datetime columns: 2" in console
    assert "Timedelta columns: 1" in console
    assert "Numeric columns: 1" in console
    pd.testing.assert_frame_equal(frame, before)


def test_arrow_csv_identifiers_match_default_reader(tmp_path, capsys):
    pytest.importorskip("pyarrow")

    path = tmp_path / "districts.csv"
    path.write_text("state,district,count\nGoa,North Goa,12\nGoa,South Goa,0\n")
    expected = data_quality_report(load_data(path))
    frame = load_data(path, dtype_backend="pyarrow")
    before = frame.copy()
    capsys.readouterr()

    report = data_quality_report(frame)

    assert report["categorical_columns"] == expected["categorical_columns"] == 2
    assert report["numeric_columns"] == expected["numeric_columns"] == 1
    assert "Categorical columns: 2" in capsys.readouterr().out
    pd.testing.assert_frame_equal(frame, before)
