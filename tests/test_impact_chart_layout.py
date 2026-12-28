"""Check text placement at preview and export resolution."""

import pytest
from matplotlib import pyplot as plt

from src.visualization.wow_factor import WowFactorVisualizations


@pytest.mark.parametrize("dpi", [100, 300])
def test_impact_labels_fit_their_panels(tmp_path, monkeypatch, dpi):
    chart = object.__new__(WowFactorVisualizations)
    chart.output_dir = tmp_path

    saved = []

    def inspect(path, **kwargs):
        saved.append(path)
        fig = plt.gcf()
        fig.set_dpi(dpi)
        fig.canvas.draw()
        investment, _, _, summary = fig.axes
        assert len(investment.texts) == 4
        assert "149%" in summary.texts[0].get_text()
        for panel in (investment, summary):
            for label in panel.texts:
                bounds = (label.get_bbox_patch() or label).get_window_extent()
                assert not bounds.overlaps(panel.title.get_window_extent())
                assert all(panel.bbox.contains(*point) for point in bounds.get_points())

    monkeypatch.setattr(plt, "savefig", inspect)
    try:
        assert chart.create_impact_dashboard() == tmp_path / "10_policy_impact_dashboard.png"
        assert saved == [tmp_path / "10_policy_impact_dashboard.png"]
    finally:
        plt.close("all")
