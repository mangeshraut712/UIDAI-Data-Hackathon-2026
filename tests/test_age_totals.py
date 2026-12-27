import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.analysis.comprehensive_analysis import UIDAIAnalyzer
from src.visualization.premium_visualizations import PremiumVisualizations


@pytest.mark.parametrize("enrol,demo,bio,ratio", [
    (3, 0, 4, None), (3, 2, 4, 2.0), (0, 2, 0, 0.0), (0, 0, 0, None),
])
def test_age_summary(tmp_path, capsys, enrol, demo, bio, ratio):
    analyzer = UIDAIAnalyzer(tmp_path)
    analyzer.data = {
        "enrolment": pd.DataFrame(dict(age_0_5=[enrol], age_5_17=[0], age_18_greater=[0])),
        "demographic": pd.DataFrame(dict(demo_age_5_17=[demo], demo_age_17_=[0])),
        "biometric": pd.DataFrame(dict(bio_age_5_17=[0], bio_age_17_=[bio])),
    }
    result = analyzer.demographic_insights()
    assert result["bio_to_demo_ratio"] == ratio
    assert result["enrolment_by_age"]["0-5"] == enrol
    text = capsys.readouterr().out.lower()
    assert "nan" not in text and "inf" not in text
    if demo == 0:
        assert "ratio: unavailable" in text


@pytest.mark.parametrize("enrol,demo", [(3, 0), (0, 2), (3, 2), (0, 0)])
def test_age_panels(tmp_path, monkeypatch, enrol, demo):
    chart = PremiumVisualizations.__new__(PremiumVisualizations)
    chart.output_dir = tmp_path
    chart.df_enrol = pd.DataFrame(dict(state=["Goa"], total=[enrol], age_0_5=[enrol],
                                       age_5_17=[0], age_18_greater=[0]))
    chart.df_demo = pd.DataFrame(dict(age_5_17=[demo], age_18_greater=[0]))
    figures = []
    monkeypatch.setattr(plt, "savefig", lambda *a, **kw: figures.append(plt.gcf()))
    try:
        chart.create_age_demographics()
        first, second, bars = figures[0].axes
        for ax, total, message in [(first, enrol, "No enrolments"),
                                   (second, demo, "No demographic updates")]:
            labels = [label.get_text() for label in ax.texts]
            assert ("100.0%" if total else message) in labels
        assert bars.patches[0].get_height() == enrol
    finally:
        plt.close("all")
