import numpy as np
import pandas as pd
import pytest

import src.analysis.advanced_analytics as aa


def forecast(values, horizon=1):
    analytics = aa.AdvancedAnalytics.__new__(aa.AdvancedAnalytics)
    analytics.df_enrol = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=len(values)),
        "total": values,
    })
    return analytics.advanced_time_series_forecast(horizon)


@pytest.mark.parametrize("days", [6, 11, 12])
def test_short_trends_keep_two_or_more_days_in_each_validation_fold(days, monkeypatch):
    score = aa.cross_val_score
    splits = []

    def checked(model, X, y, cv, scoring):
        for train, test in cv.split(X):
            assert max(train) < min(test)
            splits.append(len(test))
        return score(model, X, y, cv=cv, scoring=scoring)

    monkeypatch.setattr(aa, "cross_val_score", checked)
    result = forecast(100 + np.arange(days))
    assert min(splits) >= 2
    assert result["forecast"][0] == pytest.approx(100 + days)
    assert result["best_cv_r2"] == pytest.approx(1)


@pytest.mark.parametrize("days", [0, 1, 5])
def test_insufficient_days_skip_the_forecast(days, capsys):
    result = forecast(np.arange(days))
    assert result["best_model"] is None
    assert result["forecast"].size == 0
    assert "at least 6" in capsys.readouterr().out


def test_nonfinite_scores_cannot_select_a_winner(monkeypatch, capsys):
    monkeypatch.setattr(aa, "cross_val_score", lambda *a, **kw: np.array([np.nan, np.inf]))
    result = forecast(np.arange(12))
    assert result["best_model"] is None
    assert result["forecast"].size == 0
    assert "finite" in capsys.readouterr().out


def test_residual_band_is_described_as_a_heuristic_for_each_day(capsys):
    values = 1000 + 25 * np.arange(100) + np.random.default_rng(0).normal(0, 12, 100).round()
    result = forecast(values, 30)
    report = capsys.readouterr().out
    assert "95% CI" not in report
    assert "residual" in report.lower()
    assert "heuristic" in report.lower()
    assert result["ci_lower"].shape == result["ci_upper"].shape == (30,)
    np.testing.assert_allclose((result["ci_lower"] + result["ci_upper"]) / 2, result["forecast"])
