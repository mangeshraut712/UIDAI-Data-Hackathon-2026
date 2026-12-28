"""Processed enrolment observations can arrive in several batches per day."""

import numpy as np
import pandas as pd
import pytest

from src.analysis.advanced_analytics import AdvancedAnalytics
from src.analysis.iit_level_analytics import IITLevelAnalytics, plt


def batches(days, split):
    dates = pd.date_range("2025-03-01", periods=days)
    frames = []
    for hour, weight in ([(0, 1), (12, 3)] if split else [(0, 4)]):
        counts = weight * (np.arange(days) + 10)
        frames.append(pd.DataFrame({
            "date": dates + pd.Timedelta(hours=hour), "total": counts, "state": "Goa",
            "district": "D", "age_0_5": counts, "age_5_17": 0, "age_18_greater": 0,
        }))
    return pd.concat(frames, ignore_index=True)


def advanced(split):
    model = object.__new__(AdvancedAnalytics)
    model.df_enrol = batches(14, split)
    return model


def test_district_features_count_active_days_once():
    whole, split = [advanced(s).detect_anomalies_isolation_forest()["all_districts"]
                    for s in (False, True)]
    assert split.loc[0, "days_active"] == 14
    pd.testing.assert_frame_equal(whole, split)


def test_daily_statistics_ignore_reporting_times():
    whole, split = [advanced(s).advanced_statistical_tests() for s in (False, True)]
    for key in ("ks_test", "mann_whitney", "cohens_d", "levene"):
        assert whole[key] == split[key]


@pytest.mark.parametrize("days", [1, 2, 5, 6, 7, 8])
def test_seasonal_forecast_uses_observed_dates(tmp_path, monkeypatch, capsys, days):
    model = object.__new__(IITLevelAnalytics)
    model.output_dir = tmp_path
    model.df_enrol = batches(days, True)
    figures = []
    monkeypatch.setattr(plt, "savefig", lambda *a, **kw: figures.append(plt.gcf()))
    result = model.prophet_style_forecast(forecast_days=2)
    actual = figures[0].axes[0].lines[0].get_ydata()
    np.testing.assert_array_equal(actual, batches(days, False).total)
    assert len(result["forecast"]) == 2
    if days < 6:
        assert result["cv_r2"] is result["cv_std"] is None
        assert "unavailable" in capsys.readouterr().out
    else:
        assert np.isfinite([result["cv_r2"], result["cv_std"]]).all()
    if days < 3:
        assert "unavailable" in figures[0].axes[3].texts[0].get_text()


def test_seasonal_forecast_requires_a_dated_observation():
    model = object.__new__(IITLevelAnalytics)
    model.df_enrol = batches(2, True).assign(date=pd.NaT)
    with pytest.raises(ValueError, match="dated enrolments"):
        model.prophet_style_forecast()
