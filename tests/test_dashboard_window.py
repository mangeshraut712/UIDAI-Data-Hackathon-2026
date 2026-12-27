import pandas as pd
import pytest

from src.visualization.interactive_dashboard import ModernDashboard2026


@pytest.mark.parametrize('last', ['2025-03-07', '2025-04-07'])
def test_centered_average_requires_seven_calendar_days(last):
    dashboard = ModernDashboard2026.__new__(ModernDashboard2026)
    dates = list(pd.date_range('2025-03-01', periods=6)) + [pd.Timestamp(last)]
    dashboard.df_enrol = pd.DataFrame({'date': dates, 'total': [10] * 6 + [710]})
    daily, average = dashboard.create_temporal_chart().data
    assert list(daily.y) == [10] * 6 + [710]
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
    assert len(daily.x) == 8
    assert daily.y[4] == 17
    assert pd.isna(average.y[3])
    assert average.y[4] == pytest.approx(11)
    assert "markers" in average.mode
    assert average.connectgaps is False
