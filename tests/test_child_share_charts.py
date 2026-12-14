"""Child-share labels and bar values must follow percentage order."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.visualization.premium_visualizations import PremiumVisualizations


def charts(tmp_path, shares):
    result = PremiumVisualizations.__new__(PremiumVisualizations)
    result.output_dir = tmp_path
    result.df_enrol = pd.DataFrame([
        dict(state=state, district='District', date=date, age_0_5=share,
             age_5_17=0, age_18_greater=100-share, total=100)
        for state, share in shares
        for date in pd.date_range('2025-01-06', periods=7)
    ])
    result.df_demo = result.df_enrol[['state', 'total']].copy()
    result.df_bio = result.df_demo.copy()
    return result


@pytest.mark.parametrize('method,axis_index', [
    ('create_unique_insights', 0), ('create_comparative_heatmap', 1),
])
def test_child_share_bars_and_labels_use_percent_order(tmp_path, monkeypatch, method, axis_index):
    captured = []
    monkeypatch.setattr(plt, 'savefig', lambda *args, **kwargs: captured.append(plt.gcf()))
    visualizer = charts(tmp_path, [('Assam', 90), ('Bihar', 50), ('Zeta', 10)])
    getattr(visualizer, method)()
    axis = captured[0].axes[axis_index]
    assert [label.get_text() for label in axis.get_yticklabels()] == ['Zeta', 'Bihar', 'Assam']
    assert [bar.get_width() for bar in axis.patches] == pytest.approx([10, 50, 90])


def test_lowest_fifteen_selection_excludes_high_share_state(tmp_path, monkeypatch):
    captured = []
    monkeypatch.setattr(plt, 'savefig', lambda *args, **kwargs: captured.append(plt.gcf()))
    shares = [(f'S{index:02}', 90-index) for index in range(16)]
    charts(tmp_path, shares).create_unique_insights()
    axis = captured[0].axes[0]
    assert [label.get_text() for label in axis.get_yticklabels()] == [f'S{index:02}' for index in range(15, 0, -1)]
    assert [bar.get_width() for bar in axis.patches] == pytest.approx(list(range(75, 90)))
