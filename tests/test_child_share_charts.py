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


@pytest.mark.parametrize('sizes,expected', [([100, 100], 50), ([900, 100], 74)])
def test_state_map_uses_overall_child_share(tmp_path, monkeypatch, sizes, expected):
    from src.visualization.wow_factor import WowFactorVisualizations

    chart = WowFactorVisualizations.__new__(WowFactorVisualizations)
    chart.output_dir = tmp_path
    chart.df_enrol = pd.DataFrame([
        dict(state=name, district='A', pincode=111111, date=pd.Timestamp('2025-01-01'),
             total=n, age_0_5=n * pct // 100, age_5_17=0, age_18_greater=n * (100-pct) // 100)
        for name, n, pct in zip(['Bihar', 'Goa', 'Assam'], sizes + [0], [80, 20, 0])
    ])
    captured = []
    monkeypatch.setattr(plt, 'savefig', lambda *args, **kwargs: captured.append(plt.gcf()))
    chart.create_india_state_map()
    panel = captured[0].axes[1]
    assert list(panel.lines[0].get_xdata()) == [expected, expected]
    assert f'{expected:.1f}%' in panel.lines[0].get_label()
    assert len(panel.patches) == 2
    summary = [label.get_text() for label in captured[0].axes[-1].texts]
    assert summary[summary.index('Child %') + 1] == f'{expected:.1f}%'

    chart.df_enrol = chart.df_enrol.tail(1)
    with pytest.raises(ValueError, match='positive enrolment'):
        chart.create_india_state_map()
    assert len(captured) == 1
