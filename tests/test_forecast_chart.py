import numpy as np
import pandas as pd
import pytest

from src.visualization.premium_visualizations import PremiumVisualizations, plt


@pytest.fixture
def chart(tmp_path, monkeypatch):
    figures = []
    monkeypatch.setattr(plt, "savefig", lambda *a, **kw: figures.append(plt.gcf()))

    def plot(values, freq="D"):
        view = PremiumVisualizations.__new__(PremiumVisualizations)
        view.output_dir = tmp_path
        dates = pd.date_range("2025-01-06", periods=len(values), freq=freq)
        view.df_enrol = pd.DataFrame({"date": dates, "total": values})
        view.create_forecast_analysis()
        trend, weekly = figures[-1].axes
        line = next(line for line in trend.lines if line.get_label() == "30-Day Forecast")
        assert pd.Timestamp(line.get_xdata()[0]) == dates[-1] + pd.Timedelta(days=1)
        return line.get_ydata(), weekly.texts[-1].get_text()

    plot.figures = figures
    yield plot
    plt.close("all")


@pytest.mark.parametrize("step", [-1, 0, 1])
def test_trend_continues_from_last_day(chart, step):
    values, _ = chart(100 + step * np.arange(30))
    np.testing.assert_allclose(values, 100 + step * np.arange(30, 60))


def test_sparse_dates_use_elapsed_days(chart):
    values, _ = chart(100 + 2 * np.arange(14), freq="2D")
    np.testing.assert_allclose(values, np.arange(127, 157))


@pytest.mark.parametrize("weekday, weekend, label", [
    (100, 50, "Shortfall: 100/week"),
    (100, 0, "Shortfall: 200/week"),
    (100, 150, "Surplus: 100/week"),
    (0, 50, "Surplus: 100/week"),
    (100, 100, "No weekend gap"),
])
def test_weekly_difference_uses_same_baseline(chart, weekday, weekend, label):
    _, text = chart(([weekday] * 5 + [weekend] * 2) * 4)
    assert label in text
    assert "inf" not in text and "--" not in text and "+-" not in text


def test_missing_weekend_is_not_zero(chart):
    _, text = chart([100] * 10, freq="B")
    assert "unavailable" in text


def test_declining_forecast_stays_nonnegative(chart):
    values, _ = chart([5, 3, 1])
    np.testing.assert_array_equal(values, np.zeros(30))


def test_weekend_surplus_note_clears_sunday_label(chart):
    chart([100] * 5 + [150, 150])
    figure = chart.figures[-1]
    figure.canvas.draw()
    labels = figure.axes[1].texts
    note = labels[-1].get_bbox_patch().get_window_extent()
    assert not any(note.overlaps(label.get_window_extent()) for label in labels[:-1])


@pytest.mark.parametrize("method, label, width", [
    ("create_temporal_analysis", "7-Day Average", 7),
    ("create_forecast_analysis", "7-Day Moving Avg", 7),
    ("create_forecast_analysis", "30-Day Moving Avg", 30),
])
def test_centered_means_require_complete_calendar_windows(chart, tmp_path, method, label, width):
    dates = pd.date_range("2025-01-01", periods=75).delete(36)
    series = pd.Series(np.arange(len(dates), dtype=float), index=dates)
    series.iloc[14] = 0
    view = PremiumVisualizations.__new__(PremiumVisualizations)
    view.output_dir = tmp_path
    view.df_enrol = view.df_demo = view.df_bio = pd.DataFrame({"date": dates, "total": series.values})
    getattr(view, method)()
    trend = chart.figures[-1].axes[0]
    line = next(line for line in trend.lines if line.get_label() == label)
    expected = series.asfreq("D").rolling(width, center=True).mean().loc[dates]
    np.testing.assert_allclose(line.get_ydata(), expected, equal_nan=True)


@pytest.mark.parametrize("method", ["create_temporal_analysis", "create_forecast_analysis"])
def test_multiple_observations_cannot_fill_a_missing_day(chart, tmp_path, method):
    dates = pd.date_range("2025-03-01", periods=7).delete(2)
    data = pd.DataFrame({"date": dates.insert(1, dates[0] + pd.Timedelta(hours=12)),
                         "total": [40, 60, 100, 100, 100, 100, 100]})
    view = PremiumVisualizations.__new__(PremiumVisualizations)
    view.output_dir = tmp_path
    view.df_enrol = view.df_demo = view.df_bio = data
    getattr(view, method)()
    axes = chart.figures[-1].axes
    for axis in axes if method == "create_temporal_analysis" else axes[:1]:
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), [100, 100, np.nan, 100, 100, 100, 100])
        assert len(axis.collections[0].get_paths()) == 2
        assert axis.lines[0].get_marker() == "o"
    assert np.isnan(axes[0].lines[1].get_ydata()).all()


@pytest.mark.parametrize("method,label,width", [
    ("create_temporal_analysis", "7-Day Average", 7),
    ("create_forecast_analysis", "7-Day Moving Avg", 7),
    ("create_forecast_analysis", "30-Day Moving Avg", 30),
])
def test_isolated_complete_windows_are_visible(chart, tmp_path, method, label, width):
    dates = pd.date_range("2025-01-01", periods=2 * width + 1).delete(width)
    view = PremiumVisualizations.__new__(PremiumVisualizations)
    view.output_dir = tmp_path
    view.df_enrol = view.df_demo = view.df_bio = pd.DataFrame({
        "date": dates, "total": np.arange(len(dates)) ** 2,
    })
    getattr(view, method)()
    figure = chart.figures[-1]
    axis = figure.axes[0]
    line = next(item for item in axis.lines if item.get_label() == label)
    assert np.isfinite(line.get_ydata()).sum() == 2
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    rendered = np.asarray(canvas.buffer_rgba()).copy()
    line.set_visible(False)
    canvas.draw()
    assert np.any(rendered != np.asarray(canvas.buffer_rgba()))
