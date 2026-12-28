"""Keep chart 09's counts legible and within the canvas on small extracts."""

import pandas as pd
import pytest
from matplotlib import pyplot as plt

from src.visualization.wow_factor import WowFactorVisualizations


@pytest.fixture
def state_chart(tmp_path, monkeypatch):
    captured = []
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: captured.append(plt.gcf()))

    def render(count, last_date="2025-02-01"):
        chart = object.__new__(WowFactorVisualizations)
        chart.output_dir = tmp_path
        chart.df_enrol = pd.DataFrame({
            "state": ["Goa", "Bihar"], "district": ["A", "B"], "pincode": [1, 2],
            "date": pd.to_datetime(["2025-01-01", last_date]),
            "total": [count, 0], "age_0_5": [count, 0], "age_5_17": 0, "age_18_greater": 0,
        })
        chart.create_india_state_map()
        figure = captured[-1]
        figure.canvas.draw()
        return figure

    return render


@pytest.mark.parametrize("count", [1, 123, 1_234_567])
def test_volume_labels_fit_inside_plot_and_show_exact_counts(state_chart, count):
    figure = state_chart(count)
    volume = figure.axes[0]
    assert all(t.get_window_extent().x1 <= volume.bbox.x1 for t in volume.texts)
    assert [t.get_text() for t in volume.texts] == [f"{count:,}", "0"]
    assert list(figure.axes[3].lines[0].get_ydata()) == [count, 0]
    assert f"{count:,}\nTotal" in [t.get_text() for t in figure.axes[4].texts]


def test_empty_slices_do_not_stack_labels(state_chart):
    figure = state_chart(123)
    for index in (2, 4):
        texts = [t.get_text() for t in figure.axes[index].texts]
        assert "0.0%" not in texts
        assert texts.count("100.0%") == 1


def test_monthly_chart_preserves_missing_months_and_recorded_zero(state_chart):
    axis = state_chart(123, "2025-05-01").axes[3]
    assert list(axis.get_xticks()[1:] - axis.get_xticks()[:-1]) == [4]
    assert len(axis.collections[0].get_paths()) == 2
    first, gap, last = axis.lines[0].get_ydata()
    assert first == 123 and pd.isna(gap) and last == 0
