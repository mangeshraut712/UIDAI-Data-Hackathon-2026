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
        draws = [np.broadcast_to(x, (100,)).copy() for x in (weekend, region, infra, rework, 1000, 47, 20)]
        with patch.object(np.random, 'RandomState') as generator:
            generator.return_value.normal.side_effect = draws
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
    result = simulate(region=np.linspace(0, 1, 100))
    output = capsys.readouterr().out
    for key, spec in (("additional_enrolments_annual", ",.0f"), ("roi_percentage", ".1f")):
        lower, upper = np.percentile(result["results"][key], [5, 95])
        assert lower < upper
        assert result["stats"][key]["p5"] == pytest.approx(lower)
        assert result["stats"][key]["p95"] == pytest.approx(upper)
        unit = "%" if key == "roi_percentage" else ""
        assert f"90% simulation interval: [{lower:{spec}}{unit}, {upper:{spec}}{unit}]" in output


def test_roi_break_even_and_interval_on_chart(simulate, monkeypatch):
    charts = []
    monkeypatch.setattr(plt, 'savefig', lambda *args, **kwargs: charts.append(plt.gcf()))
    simulate()
    axis = charts[0].axes[0]
    lines = {line.get_label(): line.get_xdata()[0] for line in axis.lines}
    assert lines['Break-even (0%)'] == 0
    assert '90% simulation interval' in axis.get_legend_handles_labels()[1]


def test_simulation_preserves_callers_random_stream_and_seeded_results(tmp_path, monkeypatch):
    analyst = object.__new__(IITLevelAnalytics)
    analyst.output_dir = tmp_path
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: None)
    original = np.random.get_state()
    try:
        reference = np.random.RandomState(913)
        np.random.seed(913)
        # Leave a cached normal variate in the caller's generator.
        np.random.normal()
        reference.normal()
        first = analyst.monte_carlo_impact_simulation(20)["results"]
        np.testing.assert_array_equal(np.random.normal(size=5), reference.normal(size=5))
        second = analyst.monte_carlo_impact_simulation(20)["results"]
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        legacy = np.random.RandomState(42)
        legacy.normal(size=5 * 20)
        np.testing.assert_array_equal(first["total_investment"], legacy.normal(47, 10, 20))
    finally:
        np.random.set_state(original)
