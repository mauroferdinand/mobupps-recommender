"""Train ItemItemRecommender using Step 3 train-only positive signals."""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.recommender import ItemItemRecommender


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--signals", type=Path, default=ROOT / "reports/signals/positive_user_app.csv")
    parser.add_argument("--user-id", type=str)
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()
    users = pd.read_csv(args.data_dir / "users.csv")
    apps = pd.read_csv(args.data_dir / "apps.csv")
    signals = pd.read_csv(args.signals)
    model = ItemItemRecommender(users_df=users, apps_df=apps)
    model.fit(signals)
    user_id = args.user_id or str(users["user_id"].iloc[0])
    print(f"Recommendations for {user_id}:")
    for rank, app in enumerate(model.recommend(user_id, args.n), 1):
        print(f"{rank:2}. {app}")


if __name__ == "__main__":
    main()