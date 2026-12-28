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


@pytest.mark.parametrize("label", ["North", None])
def test_district_reports_exclude_blank_keys_without_losing_totals(tmp_path, monkeypatch, label):
    from src.visualization.dataset_coverage import dataset_coverage
    from src.visualization.premium_visualizations import PremiumVisualizations, plt

    frame = pd.DataFrame({
        "state": pd.Categorical(["Goa", "Goa", "Goa", " "]),
        "district": pd.Categorical([label, "  ", None, "South"]),
        "date": pd.date_range("2025-02-01", periods=4),
        "pincode": [1, 2, 3, 4], "total": [0, 25, 4, 3], "age_0_5": 0,
    })
    before = frame.copy()
    expected = int(label is not None)
    analyzer = UIDAIAnalyzer()
    analyzer.data = {"enrolment": frame}
    stats = analyzer.basic_statistics()["enrolment"]
    assert stats["states"] == 1
    assert stats["districts"] == expected
    assert dataset_coverage(frame) == (4, 1, expected, "1")
    view = object.__new__(PremiumVisualizations)
    view.df_enrol = frame
    view.output_dir = tmp_path
    figures = []
    monkeypatch.setattr(plt, "savefig", lambda *a, **kw: figures.append(plt.gcf()))
    view.create_unique_insights()
    district = figures[0].axes[1]
    assert len(district.patches) == expected
    if label:
        assert district.get_yticklabels()[0].get_text() == "North (Goa)"
        assert district.patches[0].get_width() == 0
    else:
        assert any("No observed districts" in text.get_text() for text in district.texts)
    assert sum(figures[0].axes[3].lines[0].get_ydata()) == 32
    pd.testing.assert_frame_equal(frame, before)
