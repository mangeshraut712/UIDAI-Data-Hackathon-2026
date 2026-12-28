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


def test_daily_summary_is_unchanged_by_intraday_batches(capsys):
    def report(split):
        dates = pd.to_datetime(["2025-02-03", "2025-02-06"])
        counts = [120, 90]
        if split:
            dates = [dates[0] + pd.Timedelta(hours=15), dates[1], dates[0] + pd.Timedelta(hours=8)]
            counts = [50, 90, 70]
        frame = pd.DataFrame({"date": dates})
        analyzer = UIDAIAnalyzer()
        analyzer.data = {
            "enrolment": frame.assign(age_0_5=counts, age_5_17=0, age_18_greater=0),
            "demographic": frame.assign(demo_age_5_17=counts, demo_age_17_=counts),
            "biometric": frame.assign(bio_age_5_17=0, bio_age_17_=counts),
        }
        originals = {name: table.copy() for name, table in analyzer.data.items()}
        result = analyzer.temporal_analysis()
        analyzer.generate_summary_report()
        for name, table in originals.items():
            pd.testing.assert_frame_equal(analyzer.data[name], table)
        return result, capsys.readouterr().out

    whole, whole_text = report(False)
    split, split_text = report(True)
    assert split == whole
    assert split["enrolment"]["peak_day"] == pd.Timestamp("2025-02-03")
    assert split["enrolment"]["avg_daily"] == 105
    assert split_text == whole_text
    assert "demographic updates 180 to 240, biometric updates 90 to 120" in split_text


def test_weekday_ranking_uses_observed_daily_means(capsys):
    # Two Mondays total 120. Tuesday's two batches total 90 on a single date.
    dates = pd.to_datetime(["2025-02-03 10:00", "2025-02-10 10:00",
                            "2025-02-04 08:00", "2025-02-04 12:00"])
    frame = pd.DataFrame({"date": dates})
    analyzer = UIDAIAnalyzer()
    analyzer.data = {
        "enrolment": frame.assign(age_0_5=[120, 0, 45, 45], age_5_17=0, age_18_greater=0),
        "demographic": frame.assign(demo_age_5_17=0, demo_age_17_=0),
        "biometric": frame.assign(bio_age_5_17=0, bio_age_17_=0),
    }
    summary = analyzer.temporal_analysis()["enrolment"]
    assert summary["busiest_weekday"] == "Tuesday"
    assert summary["peak_day"] == dates[0].normalize()
    assert summary["avg_daily"] == 70
    printed = capsys.readouterr().out
    assert "Busiest Day of Week: Tuesday (90.00 per observed day)" in printed
    assert "Slowest Day of Week: Monday (60.00 per observed day)" in printed


def test_weekday_report_lists_all_ties_and_handles_limited_coverage(capsys):
    def report(counts):
        frame = pd.DataFrame({"date": pd.date_range("2025-02-03", periods=len(counts))})
        analyzer = UIDAIAnalyzer()
        analyzer.data = {
            "enrolment": frame.assign(age_0_5=counts, age_5_17=0, age_18_greater=0),
            "demographic": frame.assign(demo_age_5_17=0, demo_age_17_=0),
            "biometric": frame.assign(bio_age_5_17=0, bio_age_17_=0),
        }
        return analyzer.temporal_analysis()["enrolment"], capsys.readouterr().out

    tied, text = report([12, 12, 0, 0])
    assert "Busiest Days of Week: Monday, Tuesday" in text
    assert "Slowest Days of Week: Wednesday, Thursday" in text
    assert tied["busiest_weekdays"] == ["Monday", "Tuesday"]
    assert tied["busiest_weekday"] == "Monday"

    equal, text = report([0, 0, 0])
    assert "No difference across observed weekdays" in text
    assert "Slowest" not in text
    assert equal["busiest_weekdays"] == ["Monday", "Tuesday", "Wednesday"]

    single, text = report([7])
    assert "Only Monday observed" in text
    assert "Slowest" not in text
    assert single["busiest_weekday"] == "Monday"
