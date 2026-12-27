import pandas as pd

from src.analysis.comprehensive_analysis import UIDAIAnalyzer


def rankings(base):
    analyzer = UIDAIAnalyzer()
    analyzer.data = {
        "enrolment": pd.DataFrame({
            "state": ["Empty", "Valid", "Valid", "Other"],
            "district": "District", "pincode": 123456,
            "date": pd.date_range("2025-01-01", periods=4),
            "age_0_5": 0, "age_5_17": 0, "age_18_greater": [0, base, base, base],
        }),
        "demographic": pd.DataFrame({
            "state": ["Empty", "Valid", "Absent"],
            "demo_age_5_17": 1, "demo_age_17_": 0,
        }),
        "biometric": pd.DataFrame({"bio_age_5_17": [1], "bio_age_17_": [1]}),
    }
    return analyzer.unique_insights()[:2]


def test_only_rank_states_with_measurable_rates(capsys):
    child, updates = rankings(1)
    assert "Empty" not in child and "Other" in child
    assert updates.endswith(": Valid")
    output = capsys.readouterr().out.split("INSIGHT 3")[0]
    assert "50.00% update rate" in output
    assert "Empty" not in output


def test_no_positive_base_means_no_recommendations(capsys):
    assert all("unavailable" in line for line in rankings(0))
    output = capsys.readouterr().out.split("INSIGHT 3")[0].lower()
    assert "nan%" not in output and "inf%" not in output
