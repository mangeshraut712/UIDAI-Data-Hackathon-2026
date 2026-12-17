"""unique_insights counts a pincode's active days, not its rows."""

import pandas as pd

from src.analysis.comprehensive_analysis import UIDAIAnalyzer


def _row(day, pincode, total):
    return {
        "date": pd.Timestamp(day),
        "state": "Maharashtra",
        "district": "Pune",
        "pincode": pincode,
        "age_0_5": total,
        "age_5_17": 0,
        "age_18_greater": 0,
    }


def _analyzer(enrol_rows):
    analyzer = UIDAIAnalyzer()
    analyzer.data = {
        "enrolment": pd.DataFrame(enrol_rows),
        "demographic": pd.DataFrame(
            [{"date": pd.Timestamp("2025-09-01"), "state": "Maharashtra", "district": "Pune",
              "pincode": 1, "demo_age_5_17": 1, "demo_age_17_": 1}]
        ),
        "biometric": pd.DataFrame(
            [{"date": pd.Timestamp("2025-09-01"), "state": "Maharashtra", "district": "Pune",
              "pincode": 1, "bio_age_5_17": 1, "bio_age_17_": 1}]
        ),
    }
    return analyzer


def test_many_rows_on_one_day_count_as_one_active_day():
    days = ["2025-09-01", "2025-09-02", "2025-09-03", "2025-09-04"]
    rows = [_row(day, pincode, 10) for pincode in (411001, 411002, 411003, 411004) for day in days]
    # One busy camp day: ten report rows, all on the same date.
    rows += [_row("2025-09-05", 411005, 100) for _ in range(10)]

    insights = _analyzer(rows).unique_insights()

    assert "1 pincodes need permanent infrastructure" in insights
