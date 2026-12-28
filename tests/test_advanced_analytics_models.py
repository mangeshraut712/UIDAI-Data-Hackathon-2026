import numpy as np
import pandas as pd

import src.analysis.advanced_analytics as aa


def _bare(df_enrol: pd.DataFrame) -> aa.AdvancedAnalytics:
    """Build the analytics object without reading the parquet files."""
    obj = aa.AdvancedAnalytics.__new__(aa.AdvancedAnalytics)
    obj.df_enrol = df_enrol
    return obj


def _daily(totals, states=("Maharashtra",), start="2025-09-01"):
    rows = []
    dates = pd.date_range(start, periods=len(totals), freq="D")
    for date, total in zip(dates, totals):
        for state in states:
            rows.append({
                "date": date,
                "state": state,
                "district": "D",
                "pincode": 1,
                "age_0_5": total,
                "age_5_17": 0,
                "age_18_greater": 0,
                "total": total,
            })
    return pd.DataFrame(rows)


def test_feature_importance_reports_out_of_sample_r2_for_noise():
    rng = np.random.default_rng(0)
    df = _daily(rng.integers(0, 1000, size=120))
    out = _bare(df).feature_importance_analysis()

    # A depth-10 forest fits pure noise well in sample, but cannot predict it.
    assert out["train_r2"] > 0.5
    assert out["r2_score"] < 0.2
    assert out["r2_score"] < out["train_r2"]


def test_feature_importance_finds_a_real_weekday_signal():
    totals = [500 if d.dayofweek < 5 else 50 for d in pd.date_range("2025-09-01", periods=140)]
    out = _bare(_daily(totals)).feature_importance_analysis()

    assert out["r2_score"] > 0.9
    top = out["importance"].iloc[0]["feature"]
    assert top in {"weekday", "is_weekend"}


def test_feature_importance_handles_too_few_dates_for_cv():
    out = _bare(_daily([10, 20, 30, 40, 50])).feature_importance_analysis()
    assert np.isnan(out["r2_score"])


def test_feature_importance_scores_small_inputs_with_two_dates_per_fold():
    out = _bare(_daily([100, 110, 90, 105, 95, 20])).feature_importance_analysis()
    assert not np.isnan(out["r2_score"])


def test_cv_folds_never_split_one_date(monkeypatch):
    seen = []
    real = aa.cross_val_score

    def spy(model, X, y, cv, scoring):
        seen.extend(cv)
        return real(model, X, y, cv=cv, scoring=scoring)

    monkeypatch.setattr(aa, "cross_val_score", spy)
    df = _daily(list(range(40)), states=("Maharashtra", "Kerala", "Goa"))
    _bare(df).feature_importance_analysis()

    ordered = df.sort_values("date", kind="mergesort").reset_index(drop=True)
    assert seen
    for train, test in seen:
        train_dates = set(ordered.loc[train, "date"])
        test_dates = set(ordered.loc[test, "date"])
        assert not train_dates & test_dates
        assert max(train_dates) < min(test_dates)
        assert len(test_dates) >= 2


def test_statistical_tests_do_not_add_columns_to_the_data():
    df = _daily([100, 120, 90, 110, 105, 20, 25] * 4, states=("Maharashtra", "Kerala"))
    columns = list(df.columns)
    obj = _bare(df)

    results = obj.advanced_statistical_tests()

    assert list(obj.df_enrol.columns) == columns
    assert results["mann_whitney"]["p_value"] < 0.05
    assert results["cohens_d"] > 0.8  # weekdays far above weekends
    assert "kruskal_wallis" in results


def test_weekend_statistics_give_each_observed_date_one_vote():
    daily = _daily([100] * 7 + [120] * 7 + [140] * 7 + [100] * 7)
    weekend = daily["date"].dt.day_of_week >= 5
    halves = daily.loc[weekend].copy()
    halves[["total", "age_0_5"]] //= 2
    split = pd.concat([daily.loc[~weekend], halves, halves], ignore_index=True)

    reference = _bare(daily).advanced_statistical_tests()
    actual = _bare(split).advanced_statistical_tests()

    assert reference["cohens_d"] == 0
    for metric in ("mann_whitney", "cohens_d", "levene"):
        assert actual[metric] == reference[metric]


def test_regional_comparison_uses_chart_groups(monkeypatch):
    states = ["Punjab", "Haryana", "Rajasthan", "Telangana", "Kerala", "Assam", "Goa", "Sikkim"]
    frame = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=len(states)),
        "state": states,
        "total": range(10, 18),
    })
    observed = []
    kruskal = aa.stats.kruskal

    def capture(*groups):
        observed.extend(group.tolist() for group in groups)
        return kruskal(*groups)

    monkeypatch.setattr(aa.stats, "kruskal", capture)
    _bare(frame).advanced_statistical_tests()
    # Sikkim contributes to the chart's Other slice, not a named group.
    assert observed == [[10, 11, 12], [13, 14], [15], [16]]


def test_fitted_normality_uses_lilliefors_and_avoids_claiming_normality(capsys):
    from statsmodels.stats.diagnostic import lilliefors

    for shift in (0, 18):
        counts = np.random.default_rng(42).normal(100, 10, 100).round().astype(int)
        counts[::5] += shift
        result = _bare(_daily(counts)).advanced_statistical_tests()["ks_test"]
        expected = lilliefors(counts)
        np.testing.assert_allclose([result["statistic"], result["p_value"]], expected)
        output = capsys.readouterr().out
        assert ("Reject normality" if shift else "Insufficient evidence to reject normality") in output


def test_constant_groups_do_not_produce_statistical_conclusions(capsys):
    result = _bare(_daily([10] * 14, states=("Bihar", "Kerala"))).advanced_statistical_tests()
    for name in ("ks_test", "kruskal_wallis", "mann_whitney", "levene"):
        assert result[name]["p_value"] is None
    assert result["cohens_d"] is None
    output = capsys.readouterr().out
    assert output.count("Unavailable") == 5
    for claim in ("Normal distribution", "Small effect", "Equal variances", "Not Significant"):
        assert claim not in output


def test_too_few_dates_for_fitted_normality_or_weekend_comparison():
    result = _bare(_daily([10, 20, 30])).advanced_statistical_tests()
    for name in ("ks_test", "mann_whitney", "levene"):
        assert result[name]["p_value"] is None
    assert result["cohens_d"] is None


def test_constant_regions_with_different_levels_still_support_rank_comparison():
    frame = _daily([10] * 14, states=("Bihar", "Kerala"))
    frame.loc[frame["state"] == "Kerala", "total"] = 20
    result = _bare(frame).advanced_statistical_tests()
    assert result["kruskal_wallis"]["p_value"] < 0.05
    assert result["mann_whitney"]["p_value"] is None


def test_forest_uses_whole_calendar_days_for_intraday_observations(monkeypatch):
    seen = []

    def capture(model, X, y, cv, scoring):
        seen.extend(cv)
        return np.ones(len(cv))

    monkeypatch.setattr(aa, "cross_val_score", capture)
    df = _daily(range(7))
    later = df.assign(date=df.date + pd.Timedelta(hours=12)).iloc[:-1]
    rows = pd.concat([later, df], ignore_index=True)
    original = rows.copy()
    _bare(rows).feature_importance_analysis()
    ordered = rows.date.sort_values().dt.normalize().reset_index(drop=True)
    assert len(seen) == 2
    for train, test in seen:
        assert ordered.iloc[train].max() < ordered.iloc[test].min()
        assert ordered.iloc[test].nunique() >= 2
    pd.testing.assert_frame_equal(rows, original)

    seen.clear()
    _bare(rows[rows.date.dt.day <= 5]).feature_importance_analysis()
    assert not seen
