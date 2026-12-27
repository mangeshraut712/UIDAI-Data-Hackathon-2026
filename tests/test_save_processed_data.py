"""save_processed_data should not pretend to succeed on an unknown format."""
from pathlib import Path

import pandas as pd
import pytest

from src.preprocessing.data_loader import aggregate_by_time, load_data, save_processed_data


def test_save_processed_data_writes_csv_regardless_of_format_case(tmp_path: Path) -> None:
    path = tmp_path / "enrolment.CSV"
    frame = pd.DataFrame({"state": ["MH"], "count": [1]})

    save_processed_data(frame, path, format="CSV")

    loaded = pd.read_csv(path)
    assert list(loaded.columns) == ["state", "count"]
    assert loaded.iloc[0].to_dict() == {"state": "MH", "count": 1}


def test_save_processed_data_rejects_unknown_format(tmp_path: Path) -> None:
    path = tmp_path / "enrolment.parquett"
    frame = pd.DataFrame({"state": ["KA"]})

    with pytest.raises(ValueError, match="Unsupported format"):
        save_processed_data(frame, path, format="parquett")

    assert not path.exists()


@pytest.mark.parametrize("kind", ["csv", "parquet"])
def test_monthly_counts_keep_dates_and_empty_months(tmp_path: Path, kind: str) -> None:
    source = pd.DataFrame({"event_date": ["2025-01-10", "2025-01-17", "2025-03-04"]})
    monthly = aggregate_by_time(source, "event_date")
    before = monthly.copy()
    path = tmp_path / f"monthly.{kind}"

    save_processed_data(monthly, path, format=kind)
    loaded = load_data(path)

    assert list(loaded.columns) == ["event_date", "count"]
    assert pd.to_datetime(loaded["event_date"]).tolist() == list(before.index)
    assert loaded["count"].tolist() == [2, 0, 1]
    pd.testing.assert_frame_equal(monthly, before)


def test_ambiguous_date_name_does_not_overwrite_export(tmp_path: Path) -> None:
    table = pd.DataFrame({"day": [3]}, index=pd.DatetimeIndex(["2026-01-01"], name="day"))
    path = tmp_path / "daily.csv"
    path.write_text("existing report")
    with pytest.raises(ValueError, match="day"):
        save_processed_data(table, path, format="csv")
    assert path.read_text() == "existing report"


def test_chunked_reload_preserves_month_boundaries(tmp_path: Path) -> None:
    source = pd.DataFrame({"date": ["2025-01-10", "2025-03-04"]})
    monthly = aggregate_by_time(source, "date")
    path = tmp_path / "periods.csv"
    save_processed_data(monthly, path, format="csv")

    with load_data(path, chunksize=2, parse_dates=["date"]) as reader:
        chunks = list(reader)

    assert [len(chunk) for chunk in chunks] == [2, 1]
    assert pd.concat(chunks).set_index("date")["count"].to_dict() == monthly["count"].to_dict()
