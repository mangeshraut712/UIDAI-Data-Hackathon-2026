"""Tests for aggregate_by_time."""
import pandas as pd
import pytest

from src.preprocessing.data_loader import aggregate_by_time


def test_aggregate_by_time_counts_rows_and_leaves_input_unchanged():
    original = pd.DataFrame({
        "event_date": ["2026-01-10", "2026-01-20", "2026-02-01"],
        "state": ["Maharashtra", "Maharashtra", "Kerala"],
    })
    before = original.copy()
    result = aggregate_by_time(original, "event_date", freq="M")
    pd.testing.assert_frame_equal(original, before)
    assert isinstance(result, pd.DataFrame)
    assert list(result["count"]) == [2, 1]
    assert str(result.index[0].month) == "1"
    assert str(result.index[1].month) == "2"


def test_uidai_dates_match_iso_and_parsed_dates_without_mutation():
    iso = ["2026-01-07", "2026-01-08", "2026-01-13", "2026-03-02"]
    raw = ["07-01-2026", "08-01-2026", "13-01-2026", "02-03-2026"]
    for dates in (raw, pd.Categorical(raw), iso, pd.to_datetime(iso), [raw[0], *iso[1:]]):
        frame = pd.DataFrame({"date": dates})
        before = frame.copy()
        monthly = aggregate_by_time(frame, "date")
        assert monthly.index.strftime("%Y-%m").tolist() == ["2026-01", "2026-02", "2026-03"]
        assert monthly["count"].tolist() == [3, 0, 1]
        pd.testing.assert_frame_equal(frame, before)


def test_ambiguous_uidai_dates_are_not_month_first():
    frame = pd.DataFrame({"date": ["07-01-2026", "08-01-2026"]})
    daily = aggregate_by_time(frame, "date", "D")
    assert daily.index.strftime("%Y-%m-%d").tolist() == ["2026-01-07", "2026-01-08"]


def test_calendar_end_aliases_keep_the_same_periods():
    frame = pd.DataFrame({"date": ["12-02-2024", "01-04-2024"]})
    for alias, months in [("M", [2, 3, 4]), ("Q", [3, 6]), ("Y", [12])]:
        result = aggregate_by_time(frame, "date", alias)
        assert result.index.month.tolist() == months
        pd.testing.assert_frame_equal(result, aggregate_by_time(frame, "date", alias + "E"))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("categorical", [False, True])
def test_mixed_export_dates_and_timestamps_keep_calendar_days(reverse, categorical):
    dates = ["07-01-2026", "2026-01-07 12:30:00", "08-01-2026 23:59:59",
             "2026-01-08T00:00:00.123", None]
    if reverse:
        dates.reverse()
    frame = pd.DataFrame({"date": pd.Categorical(dates) if categorical else dates})
    before = frame.copy()
    result = aggregate_by_time(frame, "date", "D")
    assert result.index.strftime("%Y-%m-%d").tolist() == ["2026-01-07", "2026-01-08"]
    assert result["count"].tolist() == [2, 2]
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("invalid", ["31-02-2026 12:00:00", "2026-02-31", "2026-01-07 25:00:00"])
def test_mixed_formats_still_reject_invalid_dates(invalid):
    frame = pd.DataFrame({"date": ["07-01-2026", invalid]})
    with pytest.raises(ValueError):
        aggregate_by_time(frame, "date")


@pytest.mark.parametrize("categorical", [True, False])
def test_uidai_days_match_loader_with_optional_padding(categorical):
    raw = ["1-2-2025", "01-2-2025", "1-02-2025", "01-02-2025"]
    dates = [*raw, "1-2-2025 12:34:00", "2025-02-01T03:04:05", None]
    frame = pd.DataFrame({"date": pd.Categorical(dates) if categorical else dates})
    original = frame.copy()
    daily = aggregate_by_time(frame, "date", "D")
    assert daily["count"].to_dict() == {pd.Timestamp("2025-02-01"): 6}
    pd.testing.assert_frame_equal(frame, original)


def test_invalid_unpadded_uidai_month_is_not_reinterpreted_as_a_day():
    with pytest.raises(ValueError):
        aggregate_by_time(pd.DataFrame({"date": ["2-13-2025"]}), "date")
