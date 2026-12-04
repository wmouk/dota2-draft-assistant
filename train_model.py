"""
Train a Dota 2 draft model with hero-pick, synergy and counterpick features.

Usage:
    python train_model.py

Pair statistics are calculated from training matches only. Training features use
cross-fitting so a match's own result cannot leak into its pair statistics.
"""
import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import KFold

DATA_PATH = Path("data/matches.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "draft_model.joblib"
INFO_PATH = MODEL_DIR / "model_info.json"
BASELINE_MODEL_PATH = MODEL_DIR / "draft_model_baseline.joblib"
BASELINE_INFO_PATH = MODEL_DIR / "baseline_model_info.json"
HERO_STATS_URL = "https://api.opendota.com/api/heroStats"

PAIR_SMOOTHING = 10.0
CV_SPLITS = 5
RANDOM_STATE = 42


def parse_ids(value):
    raw = value if isinstance(value, list) else str(value).split(",")
    ids = []
    for item in raw:
        try:
            ids.append(int(item))
        except (TypeError, ValueError):
            continue
    return ids


def get_hero_ids():
    response = requests.get(HERO_STATS_URL, timeout=30)
    response.raise_for_status()
    heroes = response.json()
    return sorted(int(hero["id"]) for hero in heroes if "id" in hero)


def encode_one_hot(radiant_ids, dire_ids, hero_ids):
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


def build_pair_statistics(rows):
    """Build smoothed pair win rates from the supplied matches only."""
    synergy = defaultdict(lambda: [0, 0])  # unordered ally pair -> [wins, games]
    counters = defaultdict(lambda: [0, 0])  # (own hero, enemy hero) -> [wins, games]

    for _, radiant, dire, radiant_win in rows:
        teams = ((radiant, bool(radiant_win)), (dire, not bool(radiant_win)))
        for team, team_won in teams:
            for i in range(len(team)):
                for j in range(i + 1, len(team)):
                    key = tuple(sorted((team[i], team[j])))
                    synergy[key][1] += 1
                    synergy[key][0] += int(team_won)

        # Directed matchup rates: how often the first hero's team beats the second.
        for own in radiant:
            for enemy in dire:
                counters[(own, enemy)][1] += 1
                counters[(own, enemy)][0] += int(bool(radiant_win))
                counters[(enemy, own)][1] += 1
                counters[(enemy, own)][0] += int(not bool(radiant_win))

    return {
        "synergy": {key: tuple(value) for key, value in synergy.items()},
        "counter": {key: tuple(value) for key, value in counters.items()},
        "smoothing": PAIR_SMOOTHING,
    }


def smoothed_rate(stat, smoothing):
    wins, games = stat
    return (wins + smoothing * 0.5) / (games + smoothing)


def pair_features(radiant, dire, stats):
    smoothing = stats["smoothing"]
    synergy = stats["synergy"]
    counter = stats["counter"]

    def team_synergy(team):
        values = []
        for i in range(len(team)):
            for j in range(i + 1, len(team)):
                key = tuple(sorted((team[i], team[j])))
                values.append(smoothed_rate(synergy.get(key, (0, 0)), smoothing))
        return float(np.mean(values)) if values else 0.5

    def team_counter(own_team, enemy_team):
        values = [
            smoothed_rate(counter.get((own, enemy), (0, 0)), smoothing)
            for own in own_team
            for enemy in enemy_team
        ]
        return float(np.mean(values)) if values else 0.5

    return np.asarray([
        team_synergy(radiant),
        team_synergy(dire),
        team_counter(radiant, dire),
        team_counter(dire, radiant),
    ], dtype=np.float32)


def encode_match(radiant, dire, hero_ids, stats):
    return np.concatenate((
        encode_one_hot(radiant, dire, hero_ids),
        pair_features(radiant, dire, stats),
    )).astype(np.float32)


def cross_fitted_training_features(rows, hero_ids):
    """Each training match is featurized using pair stats from other folds."""
    splitter = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    features = [None] * len(rows)

    for fit_indices, held_indices in splitter.split(np.arange(len(rows))):
        fit_rows = [rows[i] for i in fit_indices]
        stats = build_pair_statistics(fit_rows)
        for index in held_indices:
            _, radiant, dire, _ = rows[index]
            features[index] = encode_match(radiant, dire, hero_ids, stats)

    return np.asarray(features, dtype=np.float32)



def make_augmented(rows, base_features, hero_ids, full_stats=None):
    xs, ys = [], []
    n = len(hero_ids)

    for index, (_, radiant, dire, label) in enumerate(rows):
        if base_features is None:
            x = (
                encode_match(radiant, dire, hero_ids, full_stats)
                if full_stats is not None
                else encode_one_hot(radiant, dire, hero_ids)
            )
        else:
            x = base_features[index]

        xs.append(x)
        ys.append(label)

        # Mirror team sides: swap one-hot blocks.
        mirrored = x.copy()
        mirrored[:n], mirrored[n:2*n] = x[n:2*n], x[:n]

        # Swap synergy/counterpick features only if they exist.
        feature_start = 2 * n

        if len(x) >= feature_start + 4:
            mirrored[feature_start], mirrored[feature_start + 1] = (
                x[feature_start + 1], x[feature_start]
            )
            mirrored[feature_start + 2], mirrored[feature_start + 3] = (
                x[feature_start + 3], x[feature_start + 2]
            )

        ys.append(1 - label)
        xs.append(mirrored)

    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32)

def evaluate(model, x_test, y_test):
    probabilities = model.predict_proba(x_test)[:, list(model.classes_).index(1)]
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "log_loss": float(log_loss(y_test, probabilities, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }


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
    known_ids = set(hero_ids)
    valid_rows = []

    for _, row in df.iterrows():
        radiant = parse_ids(row["radiant_team"])
        dire = parse_ids(row["dire_team"])
        if len(radiant) != 5 or len(set(radiant)) != 5:
            continue
        if len(dire) != 5 or len(set(dire)) != 5:
            continue
        if set(radiant) & set(dire) or not set(radiant + dire).issubset(known_ids):
            continue
        try:
            label = int(row["radiant_win"])
        except (TypeError, ValueError):
            continue
        if label not in (0, 1):
            continue
        match_id = (
            int(row["match_id"])
            if "match_id" in df.columns and pd.notna(row.get("match_id"))
            else 0
        )
        valid_rows.append((match_id, radiant, dire, label))

    if len(valid_rows) < 200:
        raise RuntimeError(
            f"Only {len(valid_rows)} valid matches found. Collect at least 200; "
            "5,000-20,000 is a better starting point."
        )

    # Chronological holdout: older matches train, newer matches test.
    valid_rows.sort(key=lambda item: item[0])
    split_at = int(len(valid_rows) * 0.8)
    train_rows = valid_rows[:split_at]
    test_rows = valid_rows[split_at:]

    # Save the original working model once, before replacing draft_model.joblib.
    old_model = None
    if MODEL_PATH.exists():
        old_model = joblib.load(MODEL_PATH)
        if not BASELINE_MODEL_PATH.exists():
            joblib.dump(old_model, BASELINE_MODEL_PATH)
    if INFO_PATH.exists() and not BASELINE_INFO_PATH.exists():
        BASELINE_INFO_PATH.write_text(INFO_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    # Cross-fitted features prevent each training match from contributing its own label
    # to the synergy/counterpick values used to represent that same match.
    train_base = cross_fitted_training_features(train_rows, hero_ids)
    train_stats = build_pair_statistics(train_rows)
    x_train, y_train = make_augmented(train_rows, train_base, hero_ids)

    x_test, y_test = make_augmented(test_rows, None, hero_ids, train_stats)

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    new_metrics = evaluate(model, x_test, y_test)

    baseline_metrics = None
    baseline_model = old_model
    if baseline_model is None and BASELINE_MODEL_PATH.exists():
        baseline_model = joblib.load(BASELINE_MODEL_PATH)
    if baseline_model is not None and not isinstance(baseline_model, dict):
        x_baseline, y_baseline = make_augmented(test_rows, None, hero_ids)
        baseline_metrics = evaluate(baseline_model, x_baseline, y_baseline)

    artifact = {
        "model": model,
        "hero_ids": hero_ids,
        "pair_statistics": train_stats,
        "feature_version": 2,
        "feature_names": (
            [f"radiant_hero_{h}" for h in hero_ids]
            + [f"dire_hero_{h}" for h in hero_ids]
            + ["radiant_synergy", "dire_synergy",
               "radiant_counterpick", "dire_counterpick"]
        ),
    }

    metrics = {
        "train_matches": len(train_rows),
        "test_matches": len(test_rows),
        **new_metrics,
        "baseline_metrics_on_same_test": baseline_metrics,
        "hero_ids": hero_ids,
        "positive_class": "radiant_win",
        "model": "RandomForestClassifier",
        "feature_version": 2,
        "features": [
            "hero_one_hot",
            "ally_pair_synergy",
            "directed_counterpick",
        ],
        "pair_statistics_source": "training_matches_only",
        "training_pair_features": "5-fold cross-fitted",
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    INFO_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("New model saved:", MODEL_PATH)
    print(json.dumps(metrics, indent=2))
    if baseline_metrics:
        print("\nComparison (same test matches):")
        for metric in ("accuracy", "roc_auc", "log_loss"):
            print(
                f"{metric}: baseline={baseline_metrics[metric]:.4f}, "
                f"new={new_metrics[metric]:.4f}"
            )


if __name__ == "__main__":
    main()
