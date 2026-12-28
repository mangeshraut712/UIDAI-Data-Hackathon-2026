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


def test_timeline_retains_state_identity_and_distinguishes_missing_from_zero():
    dashboard = dashboard_for([10, 20, 0], [0, 0, 0])
    dashboard.df_enrol["state"] = pd.Categorical(["A", "B", "B"], categories=list("ABC"))
    dashboard.df_enrol["date"] = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-02-01"])
    original = dashboard.df_enrol.copy()
    figure = dashboard.create_animated_timeline()
    first, second = (frame.data[0] for frame in figure.frames)
    assert list(figure.data[0].x) == list(first.x) == list(second.x) == ["A", "B"]
    assert first.marker.color == second.marker.color
    assert list(first.y) == [10, 20]
    assert list(second.y) == [None, 0]
    assert list(figure.frames[0].data[1].text) == ["", ""]
    assert list(figure.frames[1].data[1].text) == ["N/A", "0"]
    pd.testing.assert_frame_equal(dashboard.df_enrol, original)


def test_timeline_keeps_months_observed_only_outside_top_ten():
    dashboard = ModernDashboard2026.__new__(ModernDashboard2026)
    dashboard.df_enrol = pd.DataFrame({
        "state": list("ABCDEFGHIJK"),
        "date": pd.to_datetime(["2025-12-01"] * 10 + ["2026-01-01"]),
        "total": [100] * 10 + [1],
    })
    figure = dashboard.create_animated_timeline()
    assert [frame.name for frame in figure.frames] == ["2025-12", "2026-01"]
    assert list(figure.frames[-1].data[0].y) == [None] * 10


def test_timeline_without_dated_rows_explains_empty_result():
    dashboard = dashboard_for([10], [1])
    dashboard.df_enrol["date"] = pd.NaT
    figure = dashboard.create_animated_timeline()
    assert not figure.frames
    assert "No dated state enrolments" in figure.layout.annotations[0].text
