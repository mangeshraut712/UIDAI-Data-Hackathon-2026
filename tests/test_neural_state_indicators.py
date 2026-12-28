import numpy as np
import pandas as pd
import pytest

from src.analysis import iit_level_analytics as analytics
from src.preprocessing.data_loader import normalize_state_names


def test_top_states_with_shared_prefix_keep_distinct_indicators():
    states = [
        "Dadra And Nagar Haveli", "Dadra And Nagar Haveli And Daman And Diu",
        "Assam", "Bihar", "Goa", "Karnataka", "Kerala", "Odisha", "Punjab",
        "Rajasthan", "Tamil Nadu",
    ]
    rows = pd.DataFrame({
        "date": pd.Timestamp("2025-03-01"),
        "state": states,
        "total": range(11, 0, -1),
    })
    features, _ = analytics._neural_features(normalize_state_names(rows))
    assert features.shape == (11, 15)  # Five calendar values plus ten states.
    assert len(np.unique(features, axis=0)) == len(states)
    assert np.all(np.count_nonzero(features[:-1] != features[-1], axis=1) == 1)


def test_future_totals_cannot_change_earlier_training_or_scaling():
    rows = pd.MultiIndex.from_product(
        [pd.date_range('2025-01-01', periods=31), list('ABCDEFGHIJK')],
        names=['date', 'state'],
    ).to_frame(index=False)
    rows['total'] = np.tile(np.arange(1, 12), 31)
    folds = list(analytics._neural_folds(rows))
    assert len(folds) == 2
    for train, validation in folds:
        assert train.date.max() < validation.date.min()
        assert len(train) == train.date.nunique() * 11
        assert len(validation) == validation.date.nunique() * 11
        x, held_out = analytics._neural_features(train, validation)
        # Later days exceed the training range when scaling uses the past only.
        assert held_out[:, 2].max() > 1
        assert np.all(x[train.state == 'A', 5:] == 0)
        assert np.all(held_out[validation.state == 'A', 5:] == 0)
    changed = rows.copy()
    changed.loc[330, 'total'] = 10000
    for original, revised in zip(folds, analytics._neural_folds(changed)):
        for before, after in zip(analytics._neural_features(*original),
                                 analytics._neural_features(*revised)):
            np.testing.assert_array_equal(before, after)


def test_ensemble_uses_held_out_predictions_and_refits_on_all_dates(monkeypatch):
    class TrainingMean:
        def __init__(self, **kwargs):
            pass

        def fit(self, features, target):
            self.average = np.mean(target)
            return self

        def predict(self, features):
            return np.full(len(features), self.average)

    monkeypatch.setattr(analytics, 'MLPRegressor', TrainingMean)
    model = object.__new__(analytics.IITLevelAnalytics)
    model.df_enrol = pd.DataFrame({
        'date': pd.date_range('2025-01-01', periods=6),
        'state': 'Goa',
        'total': [1, 3, 5, 7, 9, 11],
    })
    result = model.neural_network_predictor()
    # The two folds predict 2 and 4 for means 6 and 10, each with unit variance.
    assert result['ensemble_r2'] == pytest.approx((-16 - 36) / 2)
    assert result['cv_scores'] == pytest.approx([-26] * 3)
    assert [net.average for net in result['models']] == [6] * 3

    model.df_enrol = model.df_enrol.iloc[:2]
    short = model.neural_network_predictor()
    assert short['ensemble_r2'] is None
    assert short['cv_scores'] == [None] * 3


def test_neural_targets_are_per_state_day_even_with_intraday_rows(monkeypatch):
    fitted = []

    class RecordingModel:
        def __init__(self, **kwargs):
            pass

        def fit(self, features, target):
            fitted.append(target.tolist())
            return self

        def predict(self, features):
            return np.ones(len(features))

    monkeypatch.setattr(analytics, "MLPRegressor", RecordingModel)
    model = object.__new__(analytics.IITLevelAnalytics)
    dates = pd.date_range("2025-03-01", periods=2, freq="12h")
    model.df_enrol = pd.DataFrame({
        "date": list(dates) * 2, "state": ["Goa", "Goa", "Kerala", "Kerala"],
        "total": [1, 3, 5, 7],
    })
    original = model.df_enrol.copy()
    result = model.neural_network_predictor()
    assert fitted == [[4, 12]] * 3
    assert result["ensemble_r2"] is None
    pd.testing.assert_frame_equal(model.df_enrol, original)
