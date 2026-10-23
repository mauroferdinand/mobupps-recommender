"""Interpretable item-item collaborative filtering for implicit engagement.

Fit accepts raw event rows or the aggregated output of build_signals.py.
No test information is used during fit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

EVENT_WEIGHTS = {
    "af_install": 3.0,
    "af_open": 2.0,
    "af_complete_registration": 4.0,
    "af_level_achieved": 4.0,
    "af_purchase": 5.0,
}


class ItemItemRecommender:
    """Weighted cosine item-item recommender with co-occurrence shrinkage."""

    def __init__(
        self,
        apps_df: pd.DataFrame | None = None,
        users_df: pd.DataFrame | None = None,
        shrinkage: float = 20.0,
        top_k_neighbors: int = 50,
    ) -> None:
        if shrinkage < 0 or top_k_neighbors < 1:
            raise ValueError("shrinkage must be nonnegative and top_k_neighbors >= 1")
        self.apps_df = apps_df
        self.users_df = users_df
        self.shrinkage = float(shrinkage)
        self.top_k_neighbors = int(top_k_neighbors)
        self.fitted_ = False

    def fit(self, train_df: pd.DataFrame) -> "ItemItemRecommender":
        """Learn similarities exclusively from training-time positive signals."""
        if {"user_id", "app_id", "confidence"}.issubset(train_df.columns):
            signals = train_df[["user_id", "app_id", "confidence"]].copy()
        else:
            required = {"user_id", "app_id", "event_name"}
            if not required.issubset(train_df.columns):
                raise ValueError(f"Missing columns: {sorted(required - set(train_df.columns))}")
            events = train_df.loc[
                train_df["event_name"].isin(EVENT_WEIGHTS),
                ["user_id", "app_id", "event_name"],
            ].copy()
            events["weight"] = events["event_name"].map(EVENT_WEIGHTS)
            signals = (
                events.groupby(["user_id", "app_id"], as_index=False)["weight"]
                .sum()
            )
            signals["confidence"] = 1.0 + np.log1p(signals["weight"])

        signals = signals.dropna(subset=["user_id", "app_id", "confidence"])
        signals = signals.groupby(["user_id", "app_id"], as_index=False)["confidence"].max()
        signals = signals.loc[signals["confidence"] > 0].copy()

        app_ids = set(signals["app_id"].astype(str))
        if self.apps_df is not None:
            app_ids.update(self.apps_df["app_id"].dropna().astype(str))
        self.app_ids_ = sorted(app_ids)
        self.app_index_ = {app: i for i, app in enumerate(self.app_ids_)}
        self.user_ids_ = sorted(signals["user_id"].astype(str).unique())
        self.user_index_ = {user: i for i, user in enumerate(self.user_ids_)}
        n_users, n_apps = len(self.user_ids_), len(self.app_ids_)
        if n_users == 0 or n_apps == 0:
            raise ValueError("Training data contains no positive user-app interactions")

        rows = signals["user_id"].astype(str).map(self.user_index_).to_numpy()
        cols = signals["app_id"].astype(str).map(self.app_index_).to_numpy()
        weights = signals["confidence"].to_numpy(dtype=np.float64)
        self.X_ = csr_matrix((weights, (rows, cols)), shape=(n_users, n_apps))

        # Cosine similarity; sparse multiplication is cheap for 500 apps.
        gram = (self.X_.T @ self.X_).toarray()
        norms = np.sqrt(np.diag(gram))
        denom = np.outer(norms, norms)
        sim = np.divide(gram, denom, out=np.zeros_like(gram), where=denom > 0)

        # Support counts distinct users, not raw event frequency.
        binary = self.X_.copy()
        binary.data[:] = 1.0
        support = (binary.T @ binary).toarray()
        sim *= support / (support + self.shrinkage)
        np.fill_diagonal(sim, 0.0)

        # Keep each item's strongest neighbors for a compact, interpretable model.
        for col in range(n_apps):
            order = np.argsort(-sim[:, col], kind="stable")
            sim[order[self.top_k_neighbors:], col] = 0.0
        self.similarity_ = sim

        self.popularity_ = np.asarray(binary.sum(axis=0)).ravel().astype(float)
        self.allowed_ = np.ones(n_apps, dtype=bool)
        self.app_platform_ = {}
        if self.apps_df is not None:
            catalog = self.apps_df.drop_duplicates("app_id")
            if "status" in catalog:
                active = set(catalog.loc[catalog["status"].astype(str).str.lower() == "active", "app_id"].astype(str))
                self.allowed_ = np.array([app in active for app in self.app_ids_])
            if "platform" in catalog:
                self.app_platform_ = dict(zip(catalog["app_id"].astype(str), catalog["platform"].astype(str).str.lower()))
        self.user_platform_ = {}
        if self.users_df is not None and "platform" in self.users_df:
            users = self.users_df.drop_duplicates("user_id")
            self.user_platform_ = dict(zip(users["user_id"].astype(str), users["platform"].astype(str).str.lower()))
        self.fitted_ = True
        return self

    def recommend(self, user_id: str, n: int = 10) -> list[str]:
        """Return up to n active, compatible apps in descending relevance."""
        if not self.fitted_:
            raise RuntimeError("Call fit(train_df) before recommend().")
        if n <= 0:
            return []
        user_id = str(user_id)
        allowed = self.allowed_.copy()
        platform = self.user_platform_.get(user_id)
        if platform:
            allowed &= np.array([
                self.app_platform_.get(app, platform) == platform for app in self.app_ids_
            ])
        scores = self.popularity_.copy()  # Safe fallback for cold-start users.
        if user_id in self.user_index_:
            user_row = self.X_.getrow(self.user_index_[user_id])
            personalized = np.asarray(user_row @ self.similarity_).ravel()
            # Backfill zero-scored candidates with popularity, without overwhelming positive CF scores.
            scores = personalized.copy()
            scores[personalized <= 0] = -1.0 + self.popularity_[personalized <= 0] / (1.0 + self.popularity_.max())
        scores[~allowed] = -np.inf
        order = np.lexsort((np.array(self.app_ids_), -scores))
        return [self.app_ids_[i] for i in order if np.isfinite(scores[i])][:n]
