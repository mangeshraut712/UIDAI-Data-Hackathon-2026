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
    rows += [_row(f"2025-09-05 0{hour}:00", 411005, 100) for hour in range(10)]

    insights = _analyzer(rows).unique_insights()

    assert "1 pincode with high enrolment volume and few active days" in insights


def test_district_ranking_includes_real_zeros_without_unused_pairs(capsys):
    rows = [_row("2025-09-01", 1, 10), _row("2025-09-02", 1, 5),
            dict(_row("2025-09-02", 2, 0), state="Goa", district="North")]
    analyzer = _analyzer(rows)
    frame = analyzer.data["enrolment"]
    for field in ("state", "district"):
        frame[field] = frame[field].astype("category").cat.add_categories(["Unused"])
    analyzer.unique_insights()
    report = capsys.readouterr().out.split("INSIGHT 4:")[1].split("INSIGHT 5:")[0]
    entries = [" ".join(line.split()) for line in report.splitlines() if " -> " in line]
    assert entries == ["Pune , Maharashtra -> 15", "North , Goa -> 0"]


def test_unused_pincodes_do_not_change_volume_or_activity_thresholds():
    rows = [_row(f"2025-09-0{day}", code, 10) for code in range(4) for day in range(1, 5)]
    rows.append(_row("2025-09-05", 4, 1000))
    analyzer = _analyzer(rows)
    frame = analyzer.data["enrolment"]
    frame["pincode"] = pd.Categorical(frame.pincode, categories=range(20))
    assert analyzer.unique_insights()[-1].startswith("1 ")


def test_no_candidates_does_not_recommend_new_centres(capsys):
    result = _analyzer([_row("2025-09-01", 1, 100)]).unique_insights()
    assert result[-1].startswith("0 ")
    assert "need permanent" not in capsys.readouterr().out
    assert "need permanent" not in result[-1]
