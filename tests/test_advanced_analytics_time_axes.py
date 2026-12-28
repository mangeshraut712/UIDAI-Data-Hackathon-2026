import numpy as np
import pandas as pd

import src.analysis.advanced_analytics as aa


def _bare(df_enrol: pd.DataFrame) -> aa.AdvancedAnalytics:
    """Build the analytics object without reading the parquet files."""
    obj = aa.AdvancedAnalytics.__new__(aa.AdvancedAnalytics)
    obj.df_enrol = df_enrol
    return obj


def test_days_active_counts_distinct_days_not_pincode_rows():
    rows = []
    for day in ["2025-09-01", "2025-09-02", "2025-09-03"]:
        for pincode in (111, 222):
            for district in ["D0", "D1", "D2", "D3"]:
                rows.append(
                    {
                        "date": pd.Timestamp(day),
                        "state": "S",
                        "district": district,
                        "pincode": pincode,
                        "age_0_5": 5,
                        "age_5_17": 0,
                        "age_18_greater": 0,
                        "total": 5,
                    }
                )

    out = _bare(pd.DataFrame(rows)).detect_anomalies_isolation_forest()
    row = out["all_districts"].query("district == 'D0'").iloc[0]

    assert row["days_active"] == 3
    assert row["daily_avg"] == 10.0


def test_forecast_uses_the_calendar_day_axis_across_gaps(monkeypatch):
    start = pd.Timestamp("2025-09-01")
    dates = pd.to_datetime(
        [
            "2025-09-01", "2025-09-02", "2025-09-03", "2025-09-04", "2025-09-05",
            "2025-09-06", "2025-09-07", "2025-09-08", "2025-09-09", "2025-10-01",
        ]
    )
    offsets = (dates - start).days
    df = pd.DataFrame(
        {
            "date": dates,
            "age_0_5": offsets,
            "age_5_17": 0,
            "age_18_greater": 0,
            "total": offsets,
            "state": "S",
            "district": "D",
            "pincode": 1,
        }
    )
    # Pin the model choice to Linear so the fit is exact for a perfect 1/day trend
    monkeypatch.setattr(aa, "cross_val_score", lambda model, *a, **k: np.full(5, 1.0 if type(model).__name__ == "LinearRegression" else 0.0))

    out = _bare(df).advanced_time_series_forecast(forecast_days=1)

    assert np.isclose(out["forecast"][0], 31.0)
    assert out["rolling_mean"].iloc[-2] == 5
    assert pd.isna(out["rolling_mean"].iloc[-1])


def test_isolation_forest_only_scores_observed_district_pairs():
    data = pd.DataFrame({
        "state": pd.Categorical(["S1", "S2", "S2"]),
        "district": pd.Categorical(["D1", "D1", "D2"], categories=["D1", "D2", "unused"]),
        "date": pd.Timestamp("2025-01-01"),
        "total": [10, 20, 30],
        "age_0_5": [10, 20, 30],
        "age_5_17": 0,
        "age_18_greater": 0,
    })
    result = _bare(data).detect_anomalies_isolation_forest()["all_districts"]
    assert sorted(zip(result.state, result.district)) == [
        ("S1", "D1"), ("S2", "D1"), ("S2", "D2")
    ]
    assert (result.days_active == 1).all()


def test_isolation_forest_uses_daily_variation_regardless_of_row_splits():
    def features(parts):
        rows = []
        for date, total in [("2025-01-01", 100), ("2025-01-03", 200)]:
            for fraction in parts:
                count = total * fraction // 100
                rows.append((pd.Timestamp(date), "S", "D", count, count, 0, 0))
        data = pd.DataFrame(rows, columns=[
            "date", "state", "district", "total", "age_0_5", "age_5_17", "age_18_greater"
        ])
        return _bare(data).detect_anomalies_isolation_forest()["all_districts"]

    whole = features([100])
    split = features([1, 99])
    assert split.loc[0, "days_active"] == 2
    assert split.loc[0, "total_mean"] == 150
    assert np.isclose(split.loc[0, "total_std"], np.std([100, 200], ddof=1))
    pd.testing.assert_frame_equal(whole, split)


def test_intraday_rows_do_not_supply_extra_forecast_days():
    dates = pd.date_range("2025-03-01", periods=7, freq="h")
    out = _bare(pd.DataFrame({"date": dates, "total": 10})).advanced_time_series_forecast()
    assert out["daily"].tolist() == [70]
    assert out["rolling_mean"].isna().all()
    assert out["best_model"] is None


def test_district_analysis_reports_unavailable_when_no_pairs_are_observed(capsys):
    data = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=3),
        "state": pd.Categorical(["Goa", "Goa", None]),
        "district": pd.Categorical([None, "  ", "North"], categories=["North", "  ", "Unused"]),
        "age_0_5": 5, "age_5_17": 0, "age_18_greater": 0, "total": 5,
    })
    original = data.copy()
    result = _bare(data).detect_anomalies_isolation_forest(contamination=0.1)
    assert result["status"] == "unavailable"
    assert result["n_anomalies"] is None
    assert result["contamination"] == 0.1
    assert "no observed state" in result["reason"]
    assert "unavailable" in capsys.readouterr().out
    for key in ["all_districts", "anomalies"]:
        assert result[key].empty
        assert {"district", "state", "anomaly_score", "is_anomaly"} <= set(result[key])
    pd.testing.assert_frame_equal(data, original)

    data.loc[0, "district"] = "North"
    observed = _bare(data).detect_anomalies_isolation_forest()
    assert observed["all_districts"]["district"].tolist() == ["North"]
    assert observed["all_districts"]["total_sum"].tolist() == [5]
