import pandas as pd

from src.analysis.comprehensive_analysis import UIDAIAnalyzer


def summarize(capsys, states, extra=0):
    frame = pd.MultiIndex.from_product(
        [pd.date_range("2025-01-01", periods=14), states], names=["date", "state"]
    ).to_frame(index=False)
    frame["state"] = pd.Categorical(frame["state"], categories=[*states, "Unused"])
    analyzer = UIDAIAnalyzer()
    analyzer.data = {
        "enrolment": frame.assign(age_0_5=10, age_5_17=10, age_18_greater=10),
        "demographic": frame.assign(demo_age_5_17=10, demo_age_17_=10),
        "biometric": frame.assign(bio_age_5_17=10, bio_age_17_=10),
    }
    analyzer.data["enrolment"].loc[0, "age_0_5"] += extra
    analyzer.data["demographic"].loc[0, "demo_age_5_17"] += extra
    analyzer.temporal_analysis()
    top = analyzer.geographic_analysis()
    analyzer.demographic_insights()
    capsys.readouterr()
    analyzer.generate_summary_report()
    text = capsys.readouterr().out
    assert "significant" not in text.lower()
    assert "disparities" not in text.lower()
    return text, top


def test_uniform_counts_report_no_observed_difference(capsys):
    text, _ = summarize(capsys, ["A", "B"])
    assert "60 (no observed difference)" in text
    assert "420 (no observed difference)" in text
    assert "280 vs 280 (no observed difference)" in text


def test_changes_affect_the_relevant_summaries(capsys):
    text, _ = summarize(capsys, ["A", "B"], extra=1000)
    assert "60 to 1,060" in text
    assert "420 to 1,420" in text
    assert "1,280 vs 280" in text
    assert "280 vs 280 (no observed difference)" in text


def test_state_range_includes_states_outside_top_ten(capsys):
    text, top = summarize(capsys, list("ABCDEFGHIJK"), extra=-10)
    assert "410 to 420" in text
    assert len(top["top_enrolment_states"]) == 10
    assert "A" not in top["top_enrolment_states"]
