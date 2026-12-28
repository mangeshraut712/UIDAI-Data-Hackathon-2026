"""Independent visualization stages must not replace one another's output."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.visualization.generate_infographic import create_premium_infographic
from src.visualization.premium_visualizations import PremiumVisualizations


@pytest.mark.filterwarnings("error:Glyph 8377")
@pytest.mark.parametrize("summary_first", [False, True])
def test_infographic_stages_keep_both_layouts(tmp_path, monkeypatch, summary_first):
    monkeypatch.chdir(tmp_path)
    # The summary must still render the rupee sign when the default font lacks it.
    monkeypatch.setitem(plt.rcParams, "font.family", ["cmr10"])
    data = Path("data/processed")
    data.mkdir(parents=True)
    frame = pd.DataFrame({
        "state": ["Goa"], "district": ["A"], "age_0_5": [30], "age_5_17": [20],
        "age_18_greater": [50], "demo_age_5_17": [1], "demo_age_17_": [2],
        "bio_age_5_17": [2], "bio_age_17_": [3],
    })
    for name in ("enrolment", "demographic", "biometric"):
        frame.to_parquet(data / f"{name}_combined.parquet")
    charts = PremiumVisualizations()
    charts.load_data()
    stages = [charts.create_key_insights, create_premium_infographic]
    if summary_first:
        stages.reverse()

    # Keep the real layout and file writing but use small test images.
    save = plt.savefig

    def save_preview(path, **kwargs):
        kwargs["dpi"] = 30
        save(path, **kwargs)

    monkeypatch.setattr(plt, "savefig", save_preview)
    folder = Path("visualizations/infographics")
    stages[0]()
    first, = folder.glob("*.png")
    original = first.read_bytes()
    stages[1]()
    assert first.read_bytes() == original
    assert first.name == ("01_executive_summary.png" if summary_first else "02_key_insights.png")
    assert {p.name for p in folder.glob("*.png")} == {
        "01_executive_summary.png", "02_key_insights.png",
    }


def test_old_infographic_entry_point_still_builds_key_insights(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(PremiumVisualizations, "create_key_insights", lambda self: calls.append(self))
    charts = PremiumVisualizations()
    charts.create_executive_infographic()
    assert calls == [charts]
