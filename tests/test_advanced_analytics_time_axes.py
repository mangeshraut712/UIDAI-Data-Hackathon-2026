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
