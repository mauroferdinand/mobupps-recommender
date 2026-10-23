from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# 1. EVENT WEIGHTS
# ---------------------------------------------------------

EVENT_WEIGHTS = {
    "af_view": 0.0,
    "af_click": 0.0,
    "af_install": 3.0,
    "af_open": 2.0,
    "af_complete_registration": 4.0,
    "af_level_achieved": 4.0,
    "af_purchase": 5.0,
}


# ---------------------------------------------------------
# 2. TEMPORAL TRAIN / TEST SPLIT
# ---------------------------------------------------------

def split_per_user(
    df: pd.DataFrame,
    test_fraction: float = 0.2,
    min_interactions: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split interactions chronologically for each user.

    The last 20% of events are reserved for testing
    for users with at least five interactions.

    Note:
        This is not a global temporal cutoff.
        Cross-user temporal leakage remains possible.
    """

    df = df.sort_values(
        ["user_id", "event_time"],
        kind="stable"
    ).copy()

    sizes = df.groupby(
        "user_id", sort=False
    )["user_id"].transform("size")

    positions = df.groupby(
        "user_id", sort=False
    ).cumcount()

    test_counts = np.maximum(
        1,
        np.floor(sizes * test_fraction).astype(int)
    )

    is_test = (
        (sizes >= min_interactions)
        & (positions >= sizes - test_counts)
    )

    train_df = df.loc[~is_test].copy()
    test_df = df.loc[is_test].copy()

    return train_df, test_df


# ---------------------------------------------------------
# 3. POSITIVE SIGNAL AGGREGATION
# ---------------------------------------------------------

def prepare_positive_interactions(
    train_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create one positive training row per user-app pair.

    Views and clicks are not treated as confirmed engagement.
    Positive event weights are aggregated and transformed
    using log1p to reduce the effect of repeated events.
    """

    positive_events = [
        event_name
        for event_name, weight in EVENT_WEIGHTS.items()
        if weight > 0
    ]

    positive = train_df[
        train_df["event_name"].isin(positive_events)
    ].copy()

    positive["event_weight"] = positive[
        "event_name"
    ].map(EVENT_WEIGHTS)

    result = (
        positive.groupby(
            ["user_id", "app_id"],
            as_index=False
        )
        .agg(
            positive_events=("event_name", "size"),
            raw_strength=("event_weight", "sum"),
            last_positive_at=("event_time", "max"),
        )
    )

    result["target"] = 1

    result["confidence"] = (
        1.0 + np.log1p(result["raw_strength"])
    )

    return result[
        [
            "user_id",
            "app_id",
            "target",
            "positive_events",
            "raw_strength",
            "confidence",
            "last_positive_at",
        ]
    ]


# ---------------------------------------------------------
# 4. MAIN PIPELINE
# ---------------------------------------------------------

def main() -> None:

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data")
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/signals")
    )

    args = parser.parse_args()

    # -----------------------------------------------------
    # 4.1 LOAD INTERACTIONS
    # -----------------------------------------------------

    df = pd.read_csv(
        args.data_dir / "interactions.csv",
        low_memory=False
    )

    required_columns = {
        "user_id",
        "app_id",
        "event_time",
        "event_name",
    }

    missing_columns = required_columns.difference(
        df.columns
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    input_rows = len(df)

    # -----------------------------------------------------
    # 4.2 VALIDATE TIMESTAMPS
    # -----------------------------------------------------

    df["event_time"] = pd.to_datetime(
        df["event_time"],
        format="mixed",
        errors="coerce",
        utc=True,
    )

    invalid_dates = int(
        df["event_time"].isna().sum()
    )

    df = df.dropna(
        subset=[
            "user_id",
            "app_id",
            "event_time",
        ]
    ).copy()

    # -----------------------------------------------------
    # 4.3 REMOVE EXACT DUPLICATES
    # -----------------------------------------------------

    duplicates = int(
        df.duplicated().sum()
    )

    df = df.drop_duplicates().copy()

    # -----------------------------------------------------
    # 4.4 REFERENTIAL INTEGRITY
    # -----------------------------------------------------

    users = pd.read_csv(
        args.data_dir / "users.csv",
        usecols=["user_id"]
    )

    apps = pd.read_csv(
        args.data_dir / "apps.csv",
        usecols=["app_id"]
    )

    known_users = df["user_id"].isin(
        users["user_id"]
    )

    known_apps = df["app_id"].isin(
        apps["app_id"]
    )

    orphan_user_rows = int(
        (~known_users).sum()
    )

    orphan_app_rows = int(
        (~known_apps).sum()
    )

    df = df.loc[
        known_users & known_apps
    ].copy()

    # -----------------------------------------------------
    # 4.5 TEMPORAL TRAIN / TEST SPLIT
    # -----------------------------------------------------

    train_df, test_df = split_per_user(df)

    # -----------------------------------------------------
    # 4.6 BUILD POSITIVE TRAINING SIGNALS
    # -----------------------------------------------------

    signals_df = prepare_positive_interactions(
        train_df
    )

    # -----------------------------------------------------
    # 4.7 BUILD POSITIVE TEST LABELS
    # -----------------------------------------------------

    positive_events = [
        name
        for name, weight in EVENT_WEIGHTS.items()
        if weight > 0
    ]

    test_positive = (
        test_df[
            test_df["event_name"].isin(
                positive_events
            )
        ][["user_id", "app_id"]]
        .drop_duplicates()
    )

    # -----------------------------------------------------
    # 4.8 EXPORT OUTPUTS
    # -----------------------------------------------------

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    signals_df.to_csv(
        args.output_dir / "positive_user_app.csv",
        index=False
    )

    test_positive.to_csv(
        args.output_dir / "test_positive_pairs.csv",
        index=False
    )

    # -----------------------------------------------------
    # 4.9 GENERATE SUMMARY
    # -----------------------------------------------------

    summary = {
        "raw_events": input_rows,
        "invalid_timestamps": invalid_dates,
        "exact_duplicates_removed": duplicates,
        "unknown_user_events": orphan_user_rows,
        "unknown_app_events": orphan_app_rows,
        "train_events": len(train_df),
        "test_events": len(test_df),
        "positive_train_pairs": len(signals_df),
        "positive_test_pairs": len(test_positive),
        "event_weights": EVENT_WEIGHTS,
        "split": (
            "per-user last 20%; >=5 events; "
            "mixed timestamps; deduplicated"
        ),
    }

    summary_path = (
        args.output_dir / "summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nSIGNAL BUILDING SUMMARY")
    print("-" * 40)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print(
        f"\nOutputs saved to: "
        f"{args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
