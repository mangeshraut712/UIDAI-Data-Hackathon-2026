from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd
import pytest

from src.analysis.iit_level_analytics import COLORS, IITLevelAnalytics, plt


@pytest.mark.parametrize("frequency", ["B", pd.offsets.CustomBusinessDay(weekmask="Tue Thu Sat"), "W-SUN", "D"])
def test_forecast_charts_only_observed_weekdays(tmp_path, monkeypatch, frequency):
    model = IITLevelAnalytics.__new__(IITLevelAnalytics)
    model.output_dir = tmp_path
    dates = pd.date_range("2025-03-03", periods=42, freq=frequency)
    model.df_enrol = pd.DataFrame({"date": dates, "total": range(100, 142)})
    expected = model.df_enrol.groupby(dates.day_of_week)["total"].mean()
    figures = []
    save = plt.savefig

    def capture(path, **kwargs):
        figures.append(plt.gcf())
        save(path, dpi=40)

    monkeypatch.setattr(plt, "savefig", capture)
    result = model.prophet_style_forecast(forecast_days=2)
    assert len(result["forecast"]) == 2
    assert (tmp_path / "12_prophet_forecast.png").stat().st_size > 0
    weekly = figures[0].axes[1]
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    assert [tick.get_text() for tick in weekly.get_xticklabels()] == [
        days[i] for i in expected.index
    ]
    np.testing.assert_allclose([bar.get_height() for bar in weekly.patches], expected)
    assert [bar.get_facecolor() for bar in weekly.patches] == [
        to_rgba(COLORS["success" if i < 5 else "danger"]) for i in expected.index
    ]
