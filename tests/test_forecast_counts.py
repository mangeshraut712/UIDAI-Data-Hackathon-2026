import numpy as np
import pandas as pd
import pytest

from src.analysis.iit_level_analytics import IITLevelAnalytics, plt


@pytest.mark.parametrize("declining", [False, True])
def test_forecast_counts_match_plot_and_report(tmp_path, monkeypatch, capsys, declining):
    model = IITLevelAnalytics.__new__(IITLevelAnalytics)
    model.output_dir = tmp_path
    model.df_enrol = pd.DataFrame({
        "date": pd.date_range("2025-01-06", periods=84),
        "total": np.arange(84, 0, -1) if declining else np.full(84, 100),
    })
    figures = []
    monkeypatch.setattr(plt, "savefig", lambda *a, **kw: figures.append(plt.gcf()))
    result = model.prophet_style_forecast(forecast_days=60)
    forecast = result["forecast"]
    lower, upper = result["ci_95"]
    assert (0 <= lower).all() and (lower <= forecast).all() and (forecast <= upper).all()
    axis = figures[0].axes[0]
    line = next(line for line in axis.lines if line.get_label() == "Forecast")
    np.testing.assert_allclose(line.get_ydata(), forecast)
    for band in axis.collections:
        assert (band.get_paths()[0].vertices[:, 1] >= 0).all()
    vertices = axis.collections[0].get_paths()[0].vertices
    for x, lo, hi in zip(line.get_xdata(orig=False), lower, upper):
        values = vertices[vertices[:, 0] == x, 1]
        np.testing.assert_allclose([values.min(), values.max()], [lo, hi])
    output = capsys.readouterr().out
    assert f"Mean Forecast: {forecast.mean():,.0f}" in output
    assert ("unreliable estimates clipped" in axis.get_title()) == declining
    if declining:
        assert (forecast == 0).any()
        assert "below zero" in output
    else:
        np.testing.assert_allclose(forecast, 100)
        assert "below zero" not in output


def test_sparse_history_breaks_actual_and_fitted_lines_only(tmp_path, monkeypatch):
    model = IITLevelAnalytics.__new__(IITLevelAnalytics)
    model.output_dir = tmp_path
    model.df_enrol = pd.DataFrame({
        "date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-03-01"]),
        "total": [11, 0, 22],
    })
    figures = []
    monkeypatch.setattr(plt, "savefig", lambda *a, **kw: figures.append(plt.gcf()))
    result = model.prophet_style_forecast(forecast_days=1)
    actual, fitted, forecast = figures[0].axes[0].lines
    np.testing.assert_equal(actual.get_ydata(), [11, 0, np.nan, 22])
    np.testing.assert_equal(np.isnan(fitted.get_ydata()), [False, False, True, False])
    np.testing.assert_equal(forecast.get_ydata(), result["forecast"])
    assert all(line.get_marker() == "o" for line in (actual, fitted, forecast))
