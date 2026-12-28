import pandas as pd
import pytest

from src.analysis.comprehensive_analysis import UIDAIAnalyzer


@pytest.mark.parametrize("second", ["North", "South"])
def test_district_count_uses_observed_state_district_pairs(second, capsys):
    analyzer = UIDAIAnalyzer()
    analyzer.data = {
        "enrolment": pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=5),
            "state": pd.Categorical(["Assam", "Assam", "Bihar", None, "Assam"]),
            "district": pd.Categorical(["North", "North", second, "North", None]),
            "pincode": [1, 2, 3, 4, 5],
        })
    }

    stats = analyzer.basic_statistics()["enrolment"]

    assert stats["districts"] == 2
    assert stats["pincodes"] == 5
    assert "Districts: 2" in capsys.readouterr().out
