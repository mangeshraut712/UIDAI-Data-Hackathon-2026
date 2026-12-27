from unittest.mock import patch

import numpy as np
import pytest

from src.analysis.iit_level_analytics import IITLevelAnalytics, plt


@pytest.fixture
def simulate(tmp_path, monkeypatch):
    analyst = object.__new__(IITLevelAnalytics)
    analyst.output_dir = tmp_path
    monkeypatch.setattr(plt, 'savefig', lambda *args, **kwargs: None)
    state = np.random.get_state()

    def run(weekend=0, region=0, infra=0, rework=0):
        draws = [np.full(100, x) for x in (weekend, region, infra, rework, 1000, 47, 20)]
        with patch.object(np.random, 'normal', side_effect=draws):
            return analyst.monte_carlo_impact_simulation(100)

    yield run
    np.random.set_state(state)


def test_infrastructure_savings_are_relative_to_no_intervention(simulate):
    for reduction, expected in [(0, 0), (.35, 12775), (1, 36500), (1.2, 36500)]:
        results = simulate(infra=reduction)['results']
        np.testing.assert_allclose(results['additional_enrolments_annual'], expected)
        np.testing.assert_allclose(results['total_benefit'], expected * 20 / 1e7)


def test_independent_boosts_and_unpriced_rework(simulate):
    results = simulate(weekend=.1, region=.02, rework=1)['results']
    np.testing.assert_allclose(results['additional_enrolments_annual'], 10400 + 10000)


def test_central_interval_labels_match_percentiles(simulate, capsys):
    simulate()
    assert capsys.readouterr().out.count('90% simulation interval') == 2


def test_roi_break_even_and_interval_on_chart(simulate, monkeypatch):
    charts = []
    monkeypatch.setattr(plt, 'savefig', lambda *args, **kwargs: charts.append(plt.gcf()))
    simulate()
    axis = charts[0].axes[0]
    lines = {line.get_label(): line.get_xdata()[0] for line in axis.lines}
    assert lines['Break-even (0%)'] == 0
    assert '90% simulation interval' in axis.get_legend_handles_labels()[1]
