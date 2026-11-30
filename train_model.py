"""
Train a draft win-probability model.

Each match is represented by two one-hot vectors:
- heroes picked by Radiant
- heroes picked by Dire

We augment each match by swapping the teams and inverting the label.
This encourages the model to treat the two sides symmetrically.

Usage:
    python train_model.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/matches.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "draft_model.joblib"
INFO_PATH = MODEL_DIR / "model_info.json"
HERO_STATS_URL = "https://api.opendota.com/api/heroStats"


def parse_ids(value):
    if isinstance(value, list):
        raw = value
    else:
        raw = str(value).split(",")
    ids = []
    for item in raw:
        try:
            ids.append(int(item))
        except (TypeError, ValueError):
            pass
    return ids


def get_hero_ids():
    response = requests.get(HERO_STATS_URL, timeout=30)
    response.raise_for_status()
    heroes = response.json()
    return sorted(int(hero["id"]) for hero in heroes if "id" in hero)


def encode_match(radiant_ids, dire_ids, hero_ids):
    index = {hero_id: i for i, hero_id in enumerate(hero_ids)}
    n = len(hero_ids)
    x = np.zeros(2 * n, dtype=np.float32)

    for hero_id in radiant_ids:
        if hero_id in index:
            x[index[hero_id]] = 1.0

    for hero_id in dire_ids:
        if hero_id in index:
            x[n + index[hero_id]] = 1.0

    return x


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python collect_data.py --target 5000` first."
        )

    df = pd.read_csv(DATA_PATH)
    required = {"radiant_team", "dire_team", "radiant_win"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    hero_ids = get_hero_ids()
    valid_rows = []

    for _, row in df.iterrows():
        radiant = parse_ids(row["radiant_team"])
        dire = parse_ids(row["dire_team"])

        if len(radiant) != 5 or len(set(radiant)) != 5:
            continue
        if len(dire) != 5 or len(set(dire)) != 5:
            continue
        if set(radiant) & set(dire):
            continue
        if not set(radiant + dire).issubset(set(hero_ids)):
            continue

        try:
            label = int(row["radiant_win"])
        except (TypeError, ValueError):
            continue
        if label not in (0, 1):
            continue

        match_id = int(row["match_id"]) if "match_id" in df.columns and pd.notna(row.get("match_id")) else 0
        valid_rows.append((match_id, radiant, dire, label))

    if len(valid_rows) < 200:
        raise RuntimeError(
            f"Only {len(valid_rows)} valid matches found. Collect at least 200; "
            "5,000-20,000 is a better starting point."
        )

    # Older matches are used for training, newer matches for testing.
    valid_rows.sort(key=lambda item: item[0])
    split_at = int(len(valid_rows) * 0.8)
    train_rows = valid_rows[:split_at]
    test_rows = valid_rows[split_at:]

    def make_augmented(rows):
        xs, ys = [], []
        for _, radiant, dire, label in rows:
            xs.append(encode_match(radiant, dire, hero_ids))
            ys.append(label)

            # Swap team sides and invert the result.
            xs.append(encode_match(dire, radiant, hero_ids))
            ys.append(1 - label)

        return np.asarray(xs), np.asarray(ys)

    x_train, y_train = make_augmented(train_rows)
    x_test, y_test = make_augmented(test_rows)

    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_test)[:, list(model.classes_).index(1)]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "train_matches": len(train_rows),
        "test_matches": len(test_rows),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "log_loss": float(log_loss(y_test, probabilities, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "hero_ids": hero_ids,
        "positive_class": "radiant_win",
        "model": "RandomForestClassifier",
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    INFO_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Model saved:", MODEL_PATH)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
