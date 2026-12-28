import numpy as np
import pandas as pd
import pytest

from src.visualization.premium_visualizations import PremiumVisualizations, plt


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 2, 1, 0)])
def test_cluster_names_match_counts_profiles_and_points(order, monkeypatch, tmp_path):
    profiles = [(90, 5, 5), (5, 90, 5), (5, 5, 90), (34, 33, 33)]
    rows = [profiles[i] for i in order for _ in range(i + 1)]
    chart = object.__new__(PremiumVisualizations)
    chart.output_dir = tmp_path
    chart.df_enrol = pd.DataFrame(rows, columns=["age_0_5", "age_5_17", "age_18_greater"])
    chart.df_enrol["state"] = list("ABCDEFGHIJ")
    chart.df_enrol["total"] = 100
    figures = []
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: figures.append(plt.gcf()))
    chart.create_clustering_analysis()

    counts, ages, points = figures[0].axes
    names = [f"Cluster {i}" for i in range(4)]
    for axis in (counts, ages):
        assert [tick.get_text() for tick in axis.get_xticklabels()] == names
    assert points.get_legend_handles_labels()[1] == names
    for i, series in enumerate(points.collections):
        offsets = series.get_offsets()
        assert counts.patches[i].get_height() == len(offsets)
        child, youth = offsets.mean(axis=0)
        np.testing.assert_allclose(
            [bars[i].get_height() for bars in ages.containers],
            [child, youth, 100 - child - youth],
        )


@pytest.mark.parametrize("count", [0, 3, 4])
def test_chart_handles_zero_totals_and_small_cohorts(count, monkeypatch, tmp_path):
    chart = object.__new__(PremiumVisualizations)
    chart.output_dir = tmp_path
    rows = [(90, 5, 5), (5, 90, 5), (5, 5, 90), (34, 33, 33)][:count]
    chart.df_enrol = pd.DataFrame(rows + [(0, 0, 0)],
                                  columns=["age_0_5", "age_5_17", "age_18_greater"])
    chart.df_enrol["total"] = chart.df_enrol.sum(axis=1)
    chart.df_enrol["state"] = pd.Categorical(list("ABCDE")[:count + 1], categories=list("ABCDEF"))
    figures = []
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: figures.append(plt.gcf()))
    chart.create_clustering_analysis()
    fig, = figures
    if count < 4:
        assert any("unavailable" in text.get_text() for text in fig.texts)
    else:
        assert sum(bar.get_height() for bar in fig.axes[0].patches) == count
