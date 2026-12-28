import numpy as np
import pandas as pd
import pytest

from src.analysis.iit_level_analytics import IITLevelAnalytics


def analysis(tmp_path, rows):
    obj = object.__new__(IITLevelAnalytics)
    obj.output_dir = tmp_path
    df = pd.DataFrame(rows, columns=["age_0_5", "age_5_17", "age_18_greater"])
    df["total"] = df.sum(axis=1)
    df["state"] = pd.Categorical(list("ABCDEF")[:len(df)], categories=list("ABCDEFG"))
    obj.df_enrol = df
    return obj


def test_embedding_excludes_only_observed_zero_totals(tmp_path):
    rows = [(5, 1, 6), (2, 2, 4), (4, 3, 5), (6, 4, 2), (1, 5, 3), (0, 0, 0)]
    result = analysis(tmp_path, rows).tsne_state_visualization()
    stats = result["state_stats"]
    assert result["excluded_states"] == ["F"]
    assert set(stats["state"]) == set("ABCDE")
    assert np.isfinite(stats[["tsne_1", "tsne_2"]].to_numpy()).all()
    assert result["status"] == "available"
    assert np.isfinite(result["pca_variance"]).all()
    assert (tmp_path / "11_tsne_pca_states.png").stat().st_size > 0


@pytest.mark.parametrize("rows", [
    [(0, 0, 0)], [(0, 0, 0), (1, 2, 3)], [(1, 2, 3)] * 3,
])
def test_unavailable_embedding_does_not_block_other_analyses(tmp_path, monkeypatch, rows):
    obj = analysis(tmp_path, rows)
    for method in ("prophet_style_forecast", "monte_carlo_impact_simulation", "neural_network_predictor"):
        monkeypatch.setattr(obj, method, lambda: "ran")
    result = obj.run_all()
    assert result["tsne"]["status"] == "unavailable"
    assert result["tsne"]["reason"]
    assert result["tsne"]["pca_variance"] is None
    assert not (tmp_path / "11_tsne_pca_states.png").exists()
    assert result["prophet"] == result["monte_carlo"] == result["neural_network"] == "ran"
