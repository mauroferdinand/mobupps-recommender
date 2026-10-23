"""Contract and behavior tests for the MobUpps item-item recommender.

Run from the repository root:
    python -m pytest -q tests/test_recommender.py

Fixtures are synthetic: the real MobUpps CSV files are not required.
"""

import pandas as pd
import pytest

from src.recommender import ItemItemRecommender


@pytest.fixture
def catalog():
    return pd.DataFrame(
        {
            "app_id": ["a1", "a2", "a3", "a4", "a5", "a6"],
            "status": ["active", "active", "active", "blocked", "paused", "active"],
            "platform": ["ios", "ios", "ios", "ios", "ios", "android"],
        }
    )


@pytest.fixture
def users():
    return pd.DataFrame(
        {"user_id": ["u1", "u2", "u3", "android_user"],
         "platform": ["ios", "ios", "ios", "android"]}
    )


@pytest.fixture
def signals():
    return pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2", "u3", "u3", "android_user"],
            "app_id": ["a1", "a2", "a1", "a3", "a2", "a3", "a6"],
            "confidence": [2.5, 2.0, 3.0, 2.2, 2.1, 2.3, 2.0],
        }
    )


@pytest.fixture
def fitted_model(catalog, users, signals):
    return ItemItemRecommender(
        apps_df=catalog, users_df=users, shrinkage=5, top_k_neighbors=3
    ).fit(signals)


def test_required_interface_and_fit_return_value(catalog, users, signals):
    model = ItemItemRecommender(apps_df=catalog, users_df=users)
    assert callable(model.fit)
    assert callable(model.recommend)
    assert model.fit(signals) is model
    assert isinstance(model.recommend("u1", 3), list)


def test_recommend_before_fit_raises():
    with pytest.raises(RuntimeError, match="fit"):
        ItemItemRecommender().recommend("u1", 10)


def test_known_user_returns_unique_strings_with_limit(fitted_model):
    recommendations = fitted_model.recommend("u1", 3)
    assert len(recommendations) == 3
    assert len(recommendations) == len(set(recommendations))
    assert all(isinstance(app, str) for app in recommendations)


def test_unknown_user_falls_back_without_crashing(fitted_model):
    recommendations = fitted_model.recommend("new_user", 10)
    assert isinstance(recommendations, list)
    assert len(recommendations) > 0
    assert len(recommendations) <= 10
    assert len(recommendations) == len(set(recommendations))


def test_ineligible_apps_are_excluded(fitted_model):
    for user_id in ("u1", "new_user"):
        recommendations = fitted_model.recommend(user_id, 10)
        assert "a4" not in recommendations  # blocked
        assert "a5" not in recommendations  # paused


def test_platform_compatibility(fitted_model):
    ios_recommendations = fitted_model.recommend("u1", 10)
    android_recommendations = fitted_model.recommend("android_user", 10)
    assert "a6" not in ios_recommendations
    assert set(android_recommendations) == {"a6"}


def test_n_edge_cases(fitted_model):
    assert fitted_model.recommend("u1", 0) == []
    assert fitted_model.recommend("u1", -1) == []
    assert len(fitted_model.recommend("u1", 1000)) == 3  # eligible iOS apps


def test_repeatable_ranking(fitted_model):
    assert fitted_model.recommend("u1", 10) == fitted_model.recommend("u1", 10)
    assert fitted_model.recommend("new_user", 10) == fitted_model.recommend("new_user", 10)


def test_raw_events_path_ignores_weak_only_pairs():
    events = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2", "u3"],
            "app_id": ["a1", "a2", "a1", "a3", "a3"],
            "event_name": ["af_install", "af_view", "af_open", "af_purchase", "af_click"],
        }
    )
    model = ItemItemRecommender().fit(events)
    assert set(model.app_ids_) == {"a1", "a3"}
    assert "a2" not in model.recommend("u1", 10)


def test_fit_does_not_mutate_signals(signals):
    original = signals.copy(deep=True)
    ItemItemRecommender().fit(signals)
    pd.testing.assert_frame_equal(signals, original)


@pytest.mark.parametrize(
    ("kwargs"),
    [{"shrinkage": -1}, {"top_k_neighbors": 0}],
)
def test_invalid_hyperparameters_raise(kwargs):
    with pytest.raises(ValueError):
        ItemItemRecommender(**kwargs)


def test_missing_training_columns_raise():
    with pytest.raises(ValueError, match="Missing columns"):
        ItemItemRecommender().fit(pd.DataFrame({"user_id": ["u1"]}))


def test_no_positive_events_raise():
    weak_events = pd.DataFrame(
        {"user_id": ["u1"], "app_id": ["a1"], "event_name": ["af_view"]}
    )
    with pytest.raises(ValueError, match="no positive"):
        ItemItemRecommender().fit(weak_events)
