"""Weekday labels distinguish sparse coverage from measured zeros."""

import pandas as pd

from src.visualization.premium_visualizations import PremiumVisualizations, plt


def test_weekday_totals_show_small_counts_zeros_and_gaps(tmp_path, monkeypatch):
    view = object.__new__(PremiumVisualizations)
    view.output_dir = tmp_path
    view.df_enrol = pd.DataFrame({
        "date": pd.to_datetime(["2025-09-01", "2025-09-08", "2025-09-03", "2025-09-07"]),
        "state": "Goa", "district": "North", "pincode": 1,
        "age_0_5": 0, "total": [12, 20, 0, 1234],
    })
    figures = []
    monkeypatch.setattr(plt, "savefig", lambda *a, **kw: figures.append(plt.gcf()))
    view.create_unique_insights()
    axis = figures[0].axes[2]
    figures[0].canvas.draw()
    assert [t.get_text() for t in axis.texts] == [
        "32", "N/A", "0", "N/A", "N/A", "N/A", "1,234",
    ]
    assert [(round(p.get_center()[0]), p.get_height()) for p in axis.patches] == [
        (0, 32), (2, 0), (6, 1234),
    ]
