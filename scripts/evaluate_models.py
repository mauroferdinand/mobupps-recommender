"""Reproducible offline comparison for MobUpps recommendation models.

Run: python -m scripts.evaluate_models --data-dir data --output-dir reports/evaluation

Targets are held-out positive user-app pairs (not all views/clicks).
Both models receive the same training split, candidate restrictions and labels.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_signals import EVENT_WEIGHTS, prepare_positive_interactions, split_per_user
from src.recommender import ItemItemRecommender

POSITIVE = {name for name, weight in EVENT_WEIGHTS.items() if weight > 0}


class PopularityBaseline:
    """Popularity based on distinct training users with positive engagement."""

    def __init__(self, apps_df: pd.DataFrame, users_df: pd.DataFrame):
        self.apps_df = apps_df
        self.users_df = users_df

    def fit(self, train_df: pd.DataFrame):
        pairs = (train_df[['user_id', 'app_id']]
                 .drop_duplicates())
        counts = pairs.groupby('app_id')['user_id'].nunique().to_dict()
        apps = self.apps_df.drop_duplicates('app_id')
        self.candidates = apps.loc[apps['status'].astype(str).str.lower().eq('active'),
                                   ['app_id', 'platform']].copy()
        self.candidates['app_id'] = self.candidates['app_id'].astype(str)
        self.candidates['platform'] = self.candidates['platform'].astype(str).str.lower()
        self.candidates['count'] = self.candidates['app_id'].map(counts).fillna(0)
        self.candidates = self.candidates.sort_values(['count', 'app_id'], ascending=[False, True])
        self.user_platform = dict(zip(self.users_df['user_id'].astype(str),
                                      self.users_df['platform'].astype(str).str.lower()))
        return self

    def recommend(self, user_id: str, n: int = 10) -> list[str]:
        candidates = self.candidates
        platform = self.user_platform.get(str(user_id))
        if platform:
            candidates = candidates.loc[candidates['platform'].eq(platform)]
        return candidates['app_id'].head(n).tolist()


def load_clean(data_dir: Path):
    users = pd.read_csv(data_dir / 'users.csv')
    apps = pd.read_csv(data_dir / 'apps.csv')
    events = pd.read_csv(data_dir / 'interactions.csv', low_memory=False)
    raw_rows = len(events)
    events['event_time'] = pd.to_datetime(events['event_time'], format='mixed', errors='coerce', utc=True)
    missing_time = int(events['event_time'].isna().sum())
    events = events.dropna(subset=['user_id', 'app_id', 'event_time']).copy()
    duplicate_count = int(events.duplicated().sum())
    events = events.drop_duplicates().copy()
    valid = events['user_id'].isin(users['user_id']) & events['app_id'].isin(apps['app_id'])
    invalid_ref = int((~valid).sum())
    events = events.loc[valid].copy()
    return users, apps, events, {'raw_rows': raw_rows, 'invalid_timestamps': missing_time,
                                'exact_duplicates': duplicate_count, 'orphan_rows': invalid_ref,
                                'clean_rows': len(events)}


def global_split(events: pd.DataFrame, train_fraction: float = 0.8):
    cutoff = events['event_time'].quantile(train_fraction)
    train = events.loc[events['event_time'] < cutoff].copy()
    test = events.loc[events['event_time'] >= cutoff].copy()
    return train, test, cutoff


def evaluate_one(model, test: pd.DataFrame, train_signals: pd.DataFrame,
                 apps: pd.DataFrame, users: pd.DataFrame, k: int = 10):
    """Macro-average ranking metrics over users with >=1 held-out positive pair.

    Only eligible active/platform-compatible positives count as relevant.
    Repeats of a training-positive pair are retained: task includes re-engagement.
    """
    eligible = apps.loc[apps['status'].astype(str).str.lower().eq('active'), ['app_id', 'platform']].copy()
    eligible['platform'] = eligible['platform'].astype(str).str.lower()
    user_platform = dict(zip(users['user_id'].astype(str), users['platform'].astype(str).str.lower()))
    app_platform = dict(zip(eligible['app_id'].astype(str), eligible['platform']))
    relevant = test.loc[test['event_name'].isin(POSITIVE), ['user_id', 'app_id']].drop_duplicates()
    relevant = relevant.loc[relevant['app_id'].isin(app_platform)].copy()
    relevant = relevant.loc[relevant.apply(lambda r: user_platform.get(str(r['user_id'])) == app_platform.get(str(r['app_id'])), axis=1)]
    actual_by_user = relevant.groupby('user_id')['app_id'].agg(set).to_dict()
    train_users = set(train_signals['user_id'].astype(str))
    train_pairs = set(zip(train_signals['user_id'].astype(str), train_signals['app_id'].astype(str)))
    results = []
    all_recommended = set()
    for user_id, actual in actual_by_user.items():
        uid = str(user_id)
        try:
            predictions = model.recommend(uid, k)
        except Exception as exc:
            raise RuntimeError(f'Model failed for user={uid}') from exc
        if len(predictions) != len(set(predictions)):
            raise AssertionError(f'Duplicate recommendations for {uid}')
        all_recommended.update(predictions[:k])
        hits = [int(a in actual) for a in predictions[:k]]
        recall = sum(hits) / len(actual)
        dcg = sum(hit / math.log2(pos + 2) for pos, hit in enumerate(hits))
        idcg = sum(1 / math.log2(i + 2) for i in range(min(len(actual), k)))
        ndcg = dcg / idcg if idcg else 0
        seen = sum((uid, a) in train_pairs for a in actual)
        results.append({'user_id': uid, 'recall': recall, 'ndcg': ndcg,
                        'cold_positive_user': uid not in train_users,
                        'relevant_pairs': len(actual), 'repeat_pairs': seen,
                        'empty': not bool(predictions)})
    details = pd.DataFrame(results)
    eligible_count = len(eligible)
    summary = {'recall_at_10': round(float(details['recall'].mean()), 6) if len(details) else None,
               'ndcg_at_10': round(float(details['ndcg'].mean()), 6) if len(details) else None,
               'users_evaluated': len(details), 'empty_predictions': int(details['empty'].sum()) if len(details) else 0,
               'catalog_coverage_at_10': round(len(all_recommended) / eligible_count, 6),
               'recommended_unique_apps': len(all_recommended), 'eligible_active_apps': eligible_count,
               'repeated_positive_test_pairs': int(details['repeat_pairs'].sum()) if len(details) else 0,
               'total_eligible_test_pairs': int(details['relevant_pairs'].sum()) if len(details) else 0}
    cold = details.loc[details['cold_positive_user']]
    summary['cold_positive_users'] = len(cold)
    summary['cold_recall_at_10'] = round(float(cold['recall'].mean()), 6) if len(cold) else None
    summary['cold_ndcg_at_10'] = round(float(cold['ndcg'].mean()), 6) if len(cold) else None
    return summary, details


def run_split(name, train, test, users, apps, output_dir, k):
    signals = prepare_positive_interactions(train)
    baseline = PopularityBaseline(apps, users).fit(signals)
    recommender = ItemItemRecommender(apps_df=apps, users_df=users, shrinkage=20, top_k_neighbors=50).fit(signals)
    result = {}
    for model_name, model in [('popularity', baseline), ('item_item', recommender)]:
        scores, details = evaluate_one(model, test, signals, apps, users, k)
        result[model_name] = scores
        details.to_csv(output_dir / f'{name}_{model_name}_per_user.csv', index=False)
    result['split_info'] = {'train_events': len(train), 'test_events': len(test),
                            'positive_train_pairs': len(signals),
                            'train_latest': train['event_time'].max().isoformat(),
                            'test_earliest': test['event_time'].min().isoformat(),
                            'test_before_last_train': bool(test['event_time'].min() < train['event_time'].max())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output-dir', type=Path, default=Path('reports/evaluation'))
    parser.add_argument('--k', type=int, default=10)
    args = parser.parse_args()
    if args.k != 10:
        raise ValueError('This report is configured to compare @10; use --k 10')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    users, apps, events, quality = load_clean(args.data_dir)
    per_train, per_test = split_per_user(events)
    glob_train, glob_test, cutoff = global_split(events)
    print('Evaluating per-user split...', flush=True)
    per_result = run_split('per_user', per_train, per_test, users, apps, args.output_dir, args.k)
    print('Evaluating global temporal split...', flush=True)
    global_result = run_split('global', glob_train, glob_test, users, apps, args.output_dir, args.k)
    report = {'quality': quality,
              'methodology': {'positive_events': sorted(POSITIVE), 'k': args.k,
                              'eligible_candidates': 'active apps matching user platform',
                              'ground_truth': 'distinct held-out positive user-app pairs',
                              'metric_aggregation': 'macro over users with eligible positive targets',
                              'repeated_items': 'retained; includes re-engagement',
                              'global_cutoff': cutoff.isoformat(),
                              'hyperparameters': {'shrinkage': 20, 'top_k_neighbors': 50}},
              'per_user_split': per_result, 'global_temporal_split': global_result}
    (args.output_dir / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
