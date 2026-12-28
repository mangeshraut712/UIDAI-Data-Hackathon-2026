import pandas as pd
import pytest

from src.analysis.advanced_analytics import AdvancedAnalytics


ROWS = [(10, 20, 70), (20, 40, 40), (30, 40, 30), (60, 30, 10), (50, 15, 35)]


def analytics(rows):
    frame = pd.DataFrame(rows, columns=['age_0_5', 'age_5_17', 'age_18_greater'])
    frame['total'] = frame.sum(axis=1)
    frame['state'] = list('ABCDEF')[:len(rows)]
    analysis = object.__new__(AdvancedAnalytics)
    analysis.df_enrol = frame
    return analysis


@pytest.mark.parametrize('rows', [ROWS[:4], ROWS[:1] * 6, ROWS[:3] * 2, [(0, 0, 0)]])
def test_undefined_comparison_is_explicit(rows):
    result = analytics(rows).ensemble_clustering()
    assert result['status'] == 'unavailable'
    assert result['reason']
    for key in ('kmeans_silhouette', 'hier_silhouette', 'ch_kmeans', 'ch_hier'):
        assert result[key] is None


def test_zero_total_is_reported_and_does_not_change_control():
    control = analytics(ROWS).ensemble_clustering()
    mixed = analytics(ROWS + [(0, 0, 0)]).ensemble_clustering()
    assert control['kmeans_silhouette'] == pytest.approx(0.27235, abs=1e-5)
    assert mixed['excluded_states'] == ['F']
    pd.testing.assert_frame_equal(control['state_stats'], mixed['state_stats'])
    for key in ('kmeans_silhouette', 'hier_silhouette', 'ch_kmeans', 'ch_hier'):
        assert mixed[key] == pytest.approx(control[key])


def test_unavailable_clustering_allows_later_stages(monkeypatch):
    analysis = analytics(ROWS[:4])
    analysis.df_enrol['state'] = pd.Categorical(
        analysis.df_enrol['state'], categories=list('ABCDE')
    )
    for method in ('detect_anomalies_isolation_forest', 'advanced_time_series_forecast',
                   'feature_importance_analysis', 'advanced_statistical_tests'):
        monkeypatch.setattr(analysis, method, lambda: 'ran')
    results = analysis.run_all()
    assert results['clustering']['excluded_states'] == []
    assert results['clustering']['status'] == 'unavailable'
    assert results['forecast'] == results['features'] == results['stats'] == 'ran'
