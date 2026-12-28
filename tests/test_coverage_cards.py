from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.visualization.generate_infographic import create_premium_infographic
from src.visualization.premium_visualizations import PremiumVisualizations


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("summary", [True, False])
def test_exported_coverage(tmp_path, monkeypatch, n, summary):
    monkeypatch.chdir(tmp_path)
    folder = Path("data/processed")
    folder.mkdir(parents=True)
    frame = pd.DataFrame({
        "state": ["Bihar", "Assam"], "district": "North",
        "date": pd.to_datetime(["2025-01-01", "2026-01-01"]),
        "age_0_5": 30, "age_5_17": 20, "age_18_greater": 50,
        "demo_age_5_17": 1, "demo_age_17_": 2,
        "bio_age_5_17": 2, "bio_age_17_": 3,
    })
    for source, rows in [("enrolment", 1), ("demographic", n), ("biometric", n)]:
        frame.iloc[:rows].to_parquet(folder / f"{source}_combined.parquet")

    cards = []

    def inspect(*args, **kwargs):
        y = 0.858 if summary else 0.865
        cards.extend(t.get_text() for t in plt.gcf().texts if t.get_position()[1] == y)

    monkeypatch.setattr(plt, "savefig", inspect)
    if summary:
        create_premium_infographic()
    else:
        chart = PremiumVisualizations()
        chart.load_data()
        chart.create_executive_infographic()
    assert cards == [str(1 + 2 * n), str(n), str(n), str(n)]


@pytest.mark.parametrize("n", [1, 2])
def test_state_map_coverage_uses_observed_months_and_district_pairs(tmp_path, monkeypatch, n):
    from src.visualization.wow_factor import WowFactorVisualizations

    chart = WowFactorVisualizations.__new__(WowFactorVisualizations)
    chart.output_dir = tmp_path
    chart.df_enrol = pd.DataFrame({
        "state": ["Bihar", "Assam"], "district": "North", "pincode": 111111,
        "date": pd.to_datetime(["2025-01-01", "2026-01-01"]),
        "total": 100, "age_0_5": 30, "age_5_17": 20, "age_18_greater": 50,
    }).iloc[:n].copy()
    figures = []
    monkeypatch.setattr(plt, "savefig", lambda *a, **kw: figures.append(plt.gcf()))
    chart.create_india_state_map()
    labels = [text.get_text() for text in figures[0].axes[-1].texts]
    cards = dict(zip(labels[::2], labels[1::2]))
    assert cards["Districts"] == str(n)
    assert cards["Months with data"] == str(n)


@pytest.mark.parametrize("summary", [True, False])
@pytest.mark.parametrize("count", [0, 123])
def test_summary_distinguishes_current_counts_from_original_study(
    tmp_path, monkeypatch, summary, count
):
    monkeypatch.chdir(tmp_path)
    folder = Path("data/processed")
    folder.mkdir(parents=True)
    frame = pd.DataFrame({
        "state": ["Goa"], "district": ["North"], "date": [pd.Timestamp("2025-01-01")],
        "age_0_5": count, "age_5_17": 0, "age_18_greater": 0,
        "demo_age_5_17": 10, "demo_age_17_": 5, "bio_age_5_17": 17, "bio_age_17_": 3,
    })
    for name in ("enrolment", "demographic", "biometric"):
        frame.to_parquet(folder / f"{name}_combined.parquet")
    figures = []
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: figures.append(plt.gcf()))
    if summary:
        create_premium_infographic()
    else:
        charts = PremiumVisualizations()
        charts.load_data()
        charts.create_key_insights()
    fig, = figures
    labels = [text.get_text() for text in fig.texts]
    assert "ORIGINAL STUDY FINDINGS" in labels
    assert "ORIGINAL STUDY RECOMMENDATIONS" in labels
    if summary:
        assert "ORIGINAL STUDY ROI ESTIMATES" in labels
        assert [t.get_text() for t in fig.texts if t.get_position()[1] == 0.762] == [
            str(count), "15", "20"
        ]
    age = fig.axes[1]
    if count == 0:
        assert fig.axes[0].get_xlim()[0] == 0
        assert not age.patches
        assert any("No enrolments" in t.get_text() for t in age.texts)
    else:
        assert len(age.patches) == 3
        assert [t.get_text() for t in age.texts if t.get_text()] == ["100.0%"]
