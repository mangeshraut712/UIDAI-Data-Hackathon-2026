"""The biometric table contains aggregate updates, not linked individuals."""

import pandas as pd
import pytest

from src.analysis.comprehensive_analysis import UIDAIAnalyzer


@pytest.mark.parametrize(
    "counts, expected",
    [
        ([(20, 0)], "100.00%"),
        ([(0, 20)], "0.00%"),
        ([(20, 20)], "50.00%"),
        ([(20, 0), (0, 80)], "20.00%"),
        ([(0, 0)], "unavailable"),
    ],
)
def test_biometric_share_matches_detail_and_summary(counts, expected, capsys):
    row = dict(date=pd.Timestamp("2025-03-01"), state="Kerala", district="Sample", pincode=100001)
    analyzer = UIDAIAnalyzer()
    analyzer.data = {
        "enrolment": pd.DataFrame([dict(row, age_0_5=5, age_5_17=10, age_18_greater=5)]),
        "demographic": pd.DataFrame([dict(row, demo_age_5_17=1, demo_age_17_=2)]),
        "biometric": pd.DataFrame([
            dict(row, bio_age_5_17=children, bio_age_17_=adults)
            for children, adults in counts
        ]),
    }

    insights = analyzer.unique_insights()
    detail = capsys.readouterr().out
    analyzer.generate_summary_report()
    summary = capsys.readouterr().out
    label = f"Share of biometric updates for ages 5-17: {expected}"
    assert label in insights
    for output in (detail, summary):
        assert label in output
        assert "transition" not in output.lower()
