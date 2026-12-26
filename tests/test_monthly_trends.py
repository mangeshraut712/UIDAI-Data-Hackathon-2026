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
    assert list(line.get_ydata()) == totals
    assert [' '.join(t.get_text().split()) for t in axis.get_xticklabels()] == labels
    positions = line.get_xdata()
    assert list(positions[1:] - positions[:-1]) == gaps
