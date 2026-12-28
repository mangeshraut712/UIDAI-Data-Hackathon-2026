"""Chart 04 should plot observed months in calendar order."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.visualization.premium_visualizations import PremiumVisualizations


@pytest.mark.parametrize('dates, labels, totals, gaps', [
    (['2025-03-01', '2025-01-01', '2025-02-01'],
     ['Jan', 'Feb', 'Mar'], [20, 30, 10], [1, 1]),
    (['2026-01-01', '2025-11-01', '2025-12-01'],
     ['Nov 2025', 'Dec 2025', 'Jan 2026'], [20, 30, 10], [1, 1]),
    (['2025-01-01', '2026-01-01', '2025-01-12', '2025-12-01'],
     ['Jan 2025', 'Dec 2025', 'Jan 2026'], [40, 40, 20], [11, 1]),
])
def test_monthly_totals(tmp_path, monkeypatch, dates, labels, totals, gaps):
    charts = PremiumVisualizations.__new__(PremiumVisualizations)
    charts.output_dir = tmp_path
    charts.df_enrol = pd.DataFrame({
        'state': 'State', 'district': 'District', 'age_0_5': 1,
        'date': pd.to_datetime(dates), 'total': range(10, 10 * len(dates) + 1, 10),
    })
    figures = []
    monkeypatch.setattr(plt, 'savefig', lambda *args, **kwargs: figures.append(plt.gcf()))

    charts.create_unique_insights()

    axis = figures[0].axes[3]
    line = axis.lines[0]
    observed = pd.notna(line.get_ydata())
    assert list(line.get_ydata()[observed]) == totals
    assert len(axis.collections[0].get_paths()) == 1 + sum(gap > 1 for gap in gaps)
    assert [' '.join(t.get_text().split()) for t in axis.get_xticklabels()] == labels
    positions = line.get_xdata()[observed]
    assert list(positions[1:] - positions[:-1]) == gaps


def test_sparse_month_labels_fit_without_dropping_points(tmp_path, monkeypatch):
    offsets = [0, 1, 2, 3, 24, 25, 26, 27, 60]
    charts = PremiumVisualizations.__new__(PremiumVisualizations)
    charts.output_dir = tmp_path
    charts.df_enrol = pd.DataFrame({
        'state': 'State', 'district': 'District', 'age_0_5': 1,
        'date': [pd.Timestamp('2015-01-01') + pd.DateOffset(months=m) for m in offsets],
        'total': range(10, 10 + len(offsets)),
    })
    figures = []
    monkeypatch.setattr(plt, 'savefig', lambda *args, **kwargs: figures.append(plt.gcf()))
    charts.create_unique_insights()

    fig = figures[0]
    fig.set_dpi(300)
    fig.canvas.draw()
    axis = fig.axes[3]
    positions = axis.lines[0].get_xdata()[pd.notna(axis.lines[0].get_ydata())]
    assert list(positions - positions[0]) == offsets
    ticks = axis.get_xticks()
    assert (ticks[0], ticks[-1]) == (positions[0], positions[-1])
    assert positions[4] in ticks
    boxes = [label.get_window_extent() for label in axis.get_xticklabels()]
    assert all(left.x1 < right.x0 for left, right in zip(boxes, boxes[1:]))
