from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_datetime(series: pd.Series) -> pd.Series:
    # Dataset mixes timestamps with and without fractional seconds.
    return pd.to_datetime(series, errors='coerce', format='mixed', utc=True)


def plot_bar(series: pd.Series, title: str, xlabel: str, ylabel: str,
             path: Path, horizontal: bool = False, max_items: int = 20) -> None:
    values = series.head(max_items)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    if horizontal:
        values = values.iloc[::-1]
        ax.barh(values.index.astype(str), values.to_numpy())
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    else:
        ax.bar(values.index.astype(str), values.to_numpy())
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis='x', rotation=25)
    ax.set_title(title)
    ax.grid(axis='x' if horizontal else 'y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_table(df: pd.DataFrame, name: str, output_dir: Path) -> None:
    df.to_csv(output_dir / 'tables' / f'{name}.csv', index=False)


def audit(data_dir: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'figures').mkdir(exist_ok=True)
    (output_dir / 'tables').mkdir(exist_ok=True)
    users = pd.read_csv(data_dir / 'users.csv')
    apps = pd.read_csv(data_dir / 'apps.csv')
    events = pd.read_csv(data_dir / 'interactions.csv')
    figures = output_dir / 'figures'

    # 1. Table-level completeness and uniqueness.
    for name, df in [('users', users), ('apps', apps), ('interactions', events)]:
        missing = df.isna().sum().rename('missing_count').to_frame()
        missing['missing_pct'] = (100 * missing['missing_count'] / len(df)).round(3)
        missing.index.name = 'column'
        save_table(missing.reset_index(), f'{name}_missingness', output_dir)

    events['event_ts'] = parse_datetime(events['event_time'])
    users['signup_ts'] = parse_datetime(users['signup_date'])
    apps['app_inserted_ts'] = parse_datetime(apps['app_date_inserted'])

    user_set = set(users['user_id'].dropna())
    app_set = set(apps['app_id'].dropna())
    unknown_user = ~events['user_id'].isin(user_set)
    unknown_app = ~events['app_id'].isin(app_set)
    unknown_either = unknown_user | unknown_app
    user_platform = users.set_index('user_id')['platform']
    app_platform = apps.set_index('app_id')['platform']
    joined_user_platform = events['user_id'].map(user_platform)
    joined_app_platform = events['app_id'].map(app_platform)
    user_platform_mismatch = joined_user_platform.notna() & (events['app_platform'] != joined_user_platform)
    app_platform_mismatch = joined_app_platform.notna() & (events['app_platform'] != joined_app_platform)
    signup = events['user_id'].map(users.set_index('user_id')['signup_ts'])
    inserted = events['app_id'].map(apps.set_index('app_id')['app_inserted_ts'])
    pre_signup = (events['event_ts'] < signup).fillna(False)
    pre_insertion = (events['event_ts'] < inserted).fillna(False)
    duration = pd.to_numeric(events['duration_seconds'], errors='coerce')

    event_counts = events['interaction_type'].value_counts()
    save_table(event_counts.rename_axis('interaction_type').reset_index(name='events'), 'event_types', output_dir)
    plot_bar(event_counts, 'Interaction types', 'Event type', 'Events', figures / '01_event_types.png')

    event_name_counts = events['event_name'].value_counts()
    save_table(event_name_counts.rename_axis('event_name').reset_index(name='events'), 'event_names', output_dir)
    plot_bar(event_name_counts, 'Event names', 'Events', 'Event name',
             figures / '02_event_names.png', horizontal=True)    
    
    # 2. App catalog distribution (pie + bar).
    statuses = apps['status'].fillna('<missing>').value_counts()
    save_table(statuses.rename_axis('status').reset_index(name='apps'), 'app_statuses', output_dir)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.pie(statuses, labels=statuses.index.astype(str), autopct='%1.1f%%', startangle=90)
    ax.set_title('App status distribution')
    fig.tight_layout()
    fig.savefig(figures / '03_app_statuses.png', dpi=160)
    plt.close(fig)
    categories = apps['category'].fillna('<missing>').value_counts()
    save_table(categories.rename_axis('category').reset_index(name='apps'), 'app_categories', output_dir)
    plot_bar(categories, 'App categories', 'Apps', 'Category',
             figures / '04_app_categories.png', horizontal=True)

    # 3. Per-user event volume and per-app exposure.
    user_activity = events.groupby('user_id').size().rename('events')
    app_activity = events.groupby('app_id').size().rename('events')
    save_table(user_activity.reset_index(), 'user_activity', output_dir)
    save_table(app_activity.reset_index(), 'app_activity', output_dir)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.hist(user_activity.to_numpy(), bins=45)
    ax.set_title('Distribution of events per user')
    ax.set_xlabel('Events per user')
    ax.set_ylabel('Number of users')
    ax.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / '05_user_activity.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.hist(app_activity.to_numpy(), bins=45)
    ax.set_title('Distribution of events per app')
    ax.set_xlabel('Events per app')
    ax.set_ylabel('Number of apps')
    ax.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / '06_app_activity.png', dpi=160)
    plt.close(fig)

    # 4. User-app density: use unique pairs, not raw event count.
    observed_pairs = events[['user_id', 'app_id']].drop_duplicates().shape[0]
    matrix_size = users['user_id'].nunique() * apps['app_id'].nunique()
    density = observed_pairs / matrix_size
    fig, ax = plt.subplots(figsize=(9, 2.5))
    ax.barh(['User-app matrix'], [density * 100], label='Observed')
    ax.barh(['User-app matrix'], [(1 - density) * 100], left=[density * 100], label='Unobserved')
    ax.set_xlim(0, 100)
    ax.set_xlabel('Share of possible user-app pairs (%)')
    ax.set_title('Observed density vs unobserved pairs')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.35), ncol=2)
    fig.tight_layout()
    fig.savefig(figures / '07_matrix_density.png', dpi=160)
    plt.close(fig)

    # 5. Temporal volume; preserve invalid dates in the quality report.
    daily = (events.dropna(subset=['event_ts'])
             .groupby([pd.Grouper(key='event_ts', freq='D'), 'interaction_type'])
             .size().unstack(fill_value=0))
    daily.index.name = 'date'
    save_table(daily.reset_index(), 'daily_interactions', output_dir)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    daily.plot(ax=ax)
    ax.set_title('Daily interaction volume by type')
    ax.set_xlabel('Event date (UTC)')
    ax.set_ylabel('Number of events')
    ax.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / '08_daily_events.png', dpi=160)
    plt.close(fig)

    # 6. Quality summary. Flags are not an instruction to drop every flagged row.
    metrics = {
        'row_counts': {'users': len(users), 'apps': len(apps), 'interactions': len(events)},
        'distinct_ids': {'users': int(users['user_id'].nunique()), 'apps': int(apps['app_id'].nunique())},
        'duplicates': {'users_exact': int(users.duplicated(subset=users.columns.difference(['signup_ts'])).sum()),
                       'apps_exact': int(apps.duplicated(subset=apps.columns.difference(['app_inserted_ts'])).sum()),
                       'interactions_exact': int(events.duplicated(subset=events.columns.difference(['event_ts'])).sum()),
                       'duplicate_user_ids': int(users['user_id'].duplicated().sum()),
                       'duplicate_app_ids': int(apps['app_id'].duplicated().sum())},
        'referential_integrity': {'events_unknown_user': int(unknown_user.sum()),
                                  'events_unknown_app': int(unknown_app.sum()),
                                  'events_unknown_either': int(unknown_either.sum())},
        'platform': {'event_vs_user_mismatch': int(user_platform_mismatch.sum()),
                     'event_vs_app_mismatch': int(app_platform_mismatch.sum())},
        'temporal': {'invalid_event_timestamps': int(events['event_ts'].isna().sum()),
                     'before_user_signup': int(pre_signup.sum()),
                     'before_app_inserted': int(pre_insertion.sum()),
                     'earliest_event_utc': str(events['event_ts'].min()),
                     'latest_event_utc': str(events['event_ts'].max())},
        'duration': {'missing': int(duration.isna().sum()),
                     'negative': int((duration < 0).sum()),
                     'zero': int((duration == 0).sum())},
        'user_app_matrix': {'unique_observed_pairs_raw': int(observed_pairs),
                            'possible_catalog_pairs': int(matrix_size),
                            'density': float(density), 'sparsity': float(1 - density)},
        'activity': {'median_events_per_logged_user': float(user_activity.median()),
                     'p90_events_per_logged_user': float(user_activity.quantile(.9)),
                     'catalog_users_without_events': int(users['user_id'].nunique() - user_activity.index.intersection(users['user_id']).nunique()),
                     'logged_users_under_5_events': int((user_activity < 5).sum())},
        'events_by_type': {str(k): int(v) for k, v in event_counts.items()},
        'apps_by_status': {str(k): int(v) for k, v in statuses.items()},
    }
    quality_table = pd.DataFrame([
        {'check': f'{section}.{key}', 'value': value}
        for section, values in metrics.items() if isinstance(values, dict)
        for key, value in values.items()
    ])
    save_table(quality_table, 'quality_checks', output_dir)
    (output_dir / 'summary.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2))
    print(f'\nSaved figures and tables to {output_dir.resolve()}')
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output-dir', type=Path, default=Path('reports/eda'))
    args = parser.parse_args()
    audit(args.data_dir, args.output_dir)


if __name__ == '__main__':
    main()