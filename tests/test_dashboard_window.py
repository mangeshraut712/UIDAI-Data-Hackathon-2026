import pandas as pd
import pytest

from src.visualization.interactive_dashboard import ModernDashboard2026


@pytest.mark.parametrize('last', ['2025-03-07', '2025-04-07'])
def test_centered_average_requires_seven_calendar_days(last):
    dashboard = ModernDashboard2026.__new__(ModernDashboard2026)
    dates = list(pd.date_range('2025-03-01', periods=6)) + [pd.Timestamp(last)]
    dashboard.df_enrol = pd.DataFrame({'date': dates, 'total': [10] * 6 + [710]})
    daily, average = dashboard.create_temporal_chart().data
    gap = [] if last == '2025-03-07' else [None]
    assert list(daily.y) == [10] * 6 + gap + [710]
    assert daily.fill == ('none' if gap else 'tozeroy')
    assert average.x[3] == pd.Timestamp('2025-03-04')
    if last == '2025-03-07':
        assert average.y[3] == pytest.approx(110)
    else:
        assert pd.isna(average.y[3])
    assert all(pd.isna(average.y[i]) for i in (0, 1, 2, 4, 5, 6))


def test_average_resumes_after_gap_and_aggregates_same_day_rows():
    dashboard = ModernDashboard2026.__new__(ModernDashboard2026)
    days = list(pd.date_range('2025-04-01', periods=7))
    dates = [pd.Timestamp('2025-03-01'), *days, days[3] + pd.Timedelta(hours=6)]
    dashboard.df_enrol = pd.DataFrame({'date': dates, 'total': [710] + [10] * 7 + [7]}).iloc[::-1]
    daily, average = dashboard.create_temporal_chart().data
    assert list(daily.x) == [dates[0], None, *days]
    assert daily.y[5] == 17
    assert pd.isna(average.y[3])
    assert average.y[4] == pytest.approx(11)
    assert "markers" in average.mode
    assert average.connectgaps is False


def test_daily_trace_breaks_at_missing_dates_without_filling_the_gap():
    dashboard = ModernDashboard2026.__new__(ModernDashboard2026)
    dates = pd.to_datetime(['2025-02-01', '2025-02-02', '2025-03-01', '2025-03-02', '2025-04-01'])
    dashboard.df_enrol = pd.DataFrame({'date': dates, 'total': [30, 0, 40, 50, 70]})
    daily, average = dashboard.create_temporal_chart().data
    assert list(daily.y) == [30, 0, None, 40, 50, None, 70]
    assert [date for date in daily.x if date is not None] == list(dates)
    assert daily.fill == 'none'
    assert 'markers' in daily.mode
    assert daily.connectgaps is False
    assert list(average.x) == list(dates)
    assert all(pd.isna(value) for value in average.y)
