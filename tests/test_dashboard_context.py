"""Dashboard descriptions must match the charts generated from the input tables."""

import pandas as pd
import pytest
from plotly.offline import get_plotlyjs, get_plotlyjs_version

from src.visualization.interactive_dashboard import ModernDashboard2026


@pytest.mark.parametrize('has_overview', [True, False])
@pytest.mark.parametrize('children', [10, 80])
def test_dashboard_describes_enrolments_and_separates_study_estimates(tmp_path, children, monkeypatch, has_overview):
    dashboard = ModernDashboard2026.__new__(ModernDashboard2026)
    dashboard.output_dir = tmp_path / "visualizations" / "interactive"
    dashboard.output_dir.mkdir(parents=True)
    if has_overview:
        (tmp_path / "index.html").write_text("Study overview", encoding="utf-8")
    dashboard.df_enrol = pd.DataFrame([
        (date, state, n * children, 0, n * (100 - children), n * 100)
        for date in pd.date_range('2026-01-01', periods=14)
        for n, state in enumerate(['A', 'B', 'C'], 1)
    ], columns=['date', 'state', 'age_0_5', 'age_5_17', 'age_18_greater', 'total'])
    dashboard.df_demo = pd.DataFrame({
        'state': ['A', 'B', 'C'], 'demo_age_5_17': [3, 2, 1], 'demo_age_17_': 0,
    })
    dashboard.df_bio = pd.DataFrame({
        'state': ['A', 'B', 'C'], 'bio_age_5_17': [1, 2, 3], 'bio_age_17_': 0,
    })

    profile = dashboard.create_radar_chart()
    assert profile.data[0].type == 'bar'
    assert list(profile.data[0].x) == pytest.approx([children] * 4)
    assert profile.layout.xaxis.title.text == 'Enrolment Share (%)'
    assert profile.data[0].y[0] == 'All enrolments'

    # Simulate a non-UTF-8 locale even on hosts where UTF-8 is the default.
    path_type = type(tmp_path)
    write_text = path_type.write_text

    def ascii_default(path, data, encoding=None, **kwargs):
        return write_text(path, data, encoding=encoding or "ascii", **kwargs)

    monkeypatch.setattr(path_type, "write_text", ascii_default)
    dashboard.create_dashboard()
    html = (dashboard.output_dir / 'dashboard.html').read_text(encoding='utf-8')
    assert html.count(get_plotlyjs()) == 1
    assert f"powered by Plotly.js {get_plotlyjs_version()}." in html
    if has_overview:
        assert '<a href="../../index.html">← Analysis overview</a>' in html
    else:
        assert '../../index.html' not in html
        assert '<a href="#enrolment-dynamics">Jump to charts</a>' in html
        assert html.count('id="enrolment-dynamics"') == 1
    assert 'Original study estimates' in html
    assert 'Stacked bars' in html
    assert 'up to five states' in html
    assert 'the top 10 states' not in html
    assert 'the top 15 states' not in html
    assert 'the top 25 states' not in html
    assert 'demographic updates per new enrolment' in html
    for claim in ('65% national', '62% dip', 'Bihar and Uttar Pradesh',
                  'Violin distribution', 'Radar profiling', 'Population Share'):
        assert claim not in html


def test_age_shares_skip_states_without_enrolments():
    dashboard = ModernDashboard2026.__new__(ModernDashboard2026)
    dashboard.df_enrol = pd.DataFrame({
        'state': pd.Categorical(['A', 'B'], categories=['A', 'B', 'unused']),
        'age_0_5': [10, 0], 'age_5_17': [20, 0], 'age_18_greater': [10, 0],
        'total': [40, 0],
    })

    profile = dashboard.create_radar_chart()

    for trace, expected in zip(profile.data, [25, 50, 25], strict=True):
        assert list(trace.y) == ['All enrolments', 'A']
        assert list(trace.x) == pytest.approx([expected, expected])


def test_age_shares_explain_missing_denominator():
    dashboard = ModernDashboard2026.__new__(ModernDashboard2026)
    dashboard.df_enrol = pd.DataFrame({
        'state': ['A'], 'age_0_5': [0], 'age_5_17': [0], 'age_18_greater': [0], 'total': [0],
    })

    profile = dashboard.create_radar_chart()

    assert not profile.data
    assert 'No enrolments' in profile.layout.annotations[0].text
