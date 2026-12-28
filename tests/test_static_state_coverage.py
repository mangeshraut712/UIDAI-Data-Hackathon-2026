"""Static charts must distinguish unused categories, missing states and recorded zeros."""

import pandas as pd
import pytest

from src.visualization.premium_visualizations import PremiumVisualizations, plt


@pytest.fixture
def charts(tmp_path, monkeypatch):
    view = object.__new__(PremiumVisualizations)
    view.output_dir = tmp_path
    view.figures = []
    monkeypatch.setattr(plt, "savefig", lambda *a, **kw: view.figures.append(plt.gcf()))
    view.df_enrol = pd.DataFrame({
        "state": pd.Categorical(list("ABCD"), categories=list("ABCDE")),
        "district": pd.Categorical(list("abcd"), categories=list("abcde")),
        "date": pd.date_range("2025-03-01", periods=4),
        "total": [1, 2, 3, 0], "age_0_5": [1, 2, 3, 0], "age_5_17": 0, "age_18_greater": 0,
    })
    view.df_demo = view.df_enrol.iloc[:3][["state"]].assign(total=[2, 1, 0])
    view.df_bio = view.df_enrol.iloc[:3][["state"]].assign(total=[1, 2, 1])
    yield view
    plt.close("all")


def labels(axis):
    return {tick.get_text() for tick in axis.get_yticklabels()}


def test_missing_states_do_not_change_measured_correlations(charts):
    charts.create_correlation_matrix()
    mesh = charts.figures[-1].axes[0].collections[0].get_array().reshape(6, 6)
    assert mesh[1, 0] == pytest.approx(-1)
    assert mesh[2, 0] == pytest.approx(0)


def test_geographic_rankings_use_each_tables_own_states(charts):
    charts.create_geographic_analysis()
    assert [labels(ax) for ax in charts.figures[-1].axes] == [set("ABCD"), set("ABC"), set("ABC")]


def test_volume_can_be_zero_but_age_share_needs_a_denominator(charts):
    charts.create_comparative_heatmap()
    volume, share = charts.figures[-1].axes
    assert labels(volume) == set("ABCD")
    assert labels(share) == set("ABC")


def test_district_ranking_uses_observed_pairs(charts):
    charts.create_unique_insights()
    share, districts = charts.figures[-1].axes[:2]
    assert labels(districts) == {"a (A)", "b (B)", "c (C)", "d (D)"}
    assert labels(share) == set("ABC")


def test_no_shared_states_explains_unavailable_correlations(charts):
    charts.df_demo = charts.df_demo.iloc[:0]
    charts.create_correlation_matrix()
    assert any("shared states" in t.get_text() for t in charts.figures[-1].axes[0].texts)


def test_no_positive_denominator_omits_national_line(charts):
    charts.df_enrol[["total", "age_0_5"]] = 0
    charts.create_comparative_heatmap()
    share = charts.figures[-1].axes[1]
    assert not share.lines and not share.patches
    assert "No positive enrolments" in share.texts[0].get_text()
