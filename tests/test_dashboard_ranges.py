import pandas as pd
import pytest

from src.visualization.interactive_dashboard import ModernDashboard2026


def dashboard_for(totals, updates):
    dashboard = ModernDashboard2026.__new__(ModernDashboard2026)
    states = list("ABC")[:len(totals)]
    dashboard.df_enrol = pd.DataFrame({
        "state": states, "total": totals, "age_0_5": totals,
        "age_5_17": 0, "age_18_greater": 0,
    })
    dashboard.df_demo = pd.DataFrame({
        "state": states, "demo_age_5_17": updates, "demo_age_17_": 0,
    })
    dashboard.df_bio = pd.DataFrame({
        "state": states, "bio_age_5_17": [1, 2, 1][:len(states)], "bio_age_17_": 0,
    })
    return dashboard


@pytest.mark.parametrize("totals", [[10], [10, 10], [0, 0], [10, 15, 20]])
def test_marker_sizes_are_finite_and_preserve_order(totals):
    trace = dashboard_for(totals, totals).create_3d_scatter().data[0]
    sizes = list(trace.marker.size)
    assert len(sizes) == len(totals)
    assert all(8 <= n <= 40 for n in sizes)
    if len(set(totals)) == 1:
        assert len(set(sizes)) == 1
    else:
        assert sizes == pytest.approx([40, 24, 8])


def test_inverse_and_zero_correlations_are_distinct():
    heat = dashboard_for([1, 2, 3], [3, 2, 1]).create_correlation_heatmap().data[0]
    assert (heat.zmin, heat.zmax) == (-1, 1)
    assert heat.z[0][1] == pytest.approx(-1)
    assert heat.z[0][2] == pytest.approx(0)
    assert heat.text[1][2] == "0.00"


@pytest.mark.parametrize("totals", [[10], [1, 2, 3]])
def test_constant_series_has_no_coefficient(totals):
    fig = dashboard_for(totals, [2] * len(totals)).create_correlation_heatmap()
    heat = fig.data[0]
    assert heat.z[0][1] is None
    assert heat.z[1][1] is None
    assert heat.text[1][1] == "N/A"
