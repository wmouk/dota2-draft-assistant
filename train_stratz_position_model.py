
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    roc_auc_score,
)

# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data/users/324095662/stratz_v2")
MODEL_DIR = Path("models")

PLAYERS_PATH = DATA_DIR / "match_players.csv"
MATCHES_PATH = DATA_DIR / "full_matches.csv"

MODEL_PATH = MODEL_DIR / "stratz_position_model.joblib"
INFO_PATH = MODEL_DIR / "stratz_position_model_info.json"

TEST_FRACTION = 0.20
RANDOM_STATE = 42

N_ESTIMATORS = 350
MIN_SAMPLES_LEAF = 8

# Minimum appearances required for a hero to be eligible
# for recommendation on a given position.
MIN_POSITION_MATCHES = 5

POSITIONS = [
    "POSITION_1",
    "POSITION_2",
    "POSITION_3",
    "POSITION_4",
    "POSITION_5",
]


# ============================================================
# HELPERS
# ============================================================

def parse_bool(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if pd.isna(value):
        return None

    value = str(value).strip().lower()

    if value in ("true", "1", "yes"):
        return True

    if value in ("false", "0", "no"):
        return False

    return None


def build_feature(
    position,
    candidate_hero,
    allies,
    enemies,
    is_radiant,
    hero_to_index,
):
    """
    Features:
    - Selected position
    - Candidate hero
    - Known allied heroes
    - Known enemy heroes
    - Number of known allies/enemies
    - Team side
    """

    n = len(hero_to_index)

    features = np.zeros(5 + 3 * n + 3, dtype=np.float32)

    position_index = POSITIONS.index(position)
    features[position_index] = 1.0

    candidate_offset = 5
    ally_offset = candidate_offset + n
    enemy_offset = ally_offset + n
    extra_offset = enemy_offset + n

    features[candidate_offset + hero_to_index[candidate_hero]] = 1.0

    for hero in allies:
        if hero in hero_to_index:
            features[ally_offset + hero_to_index[hero]] = 1.0

    for hero in enemies:
        if hero in hero_to_index:
            features[enemy_offset + hero_to_index[hero]] = 1.0

    features[extra_offset] = len(allies) / 4.0
    features[extra_offset + 1] = len(enemies) / 5.0
    features[extra_offset + 2] = float(is_radiant)

    return features


def make_partial_context(allies, enemies, rng):
    """
    Randomly hide some known picks during training.
    This teaches the model to work with incomplete drafts.
    """

    ally_probability = rng.uniform(0.2, 1.0)
    enemy_probability = rng.uniform(0.2, 1.0)

    partial_allies = [
        hero for hero in allies
        if rng.random() < ally_probability
    ]

    partial_enemies = [
        hero for hero in enemies
        if rng.random() < enemy_probability
    ]

    return partial_allies, partial_enemies


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():
    if not PLAYERS_PATH.exists():
        raise FileNotFoundError(PLAYERS_PATH)

    if not MATCHES_PATH.exists():
        raise FileNotFoundError(MATCHES_PATH)

    players = pd.read_csv(PLAYERS_PATH)
    matches = pd.read_csv(MATCHES_PATH)

    required_players = {
        "match_id",
        "account_id",
        "hero_id",
        "position",
        "is_radiant",
        "is_victory",
    }

    missing = required_players - set(players.columns)

    if missing:
        raise ValueError(
            f"Missing player columns: {sorted(missing)}"
        )

    required_matches = {"match_id", "start_date_time"}

    missing = required_matches - set(matches.columns)

    if missing:
        raise ValueError(
            f"Missing match columns: {sorted(missing)}"
        )

    players["is_radiant"] = players["is_radiant"].apply(parse_bool)
    players["is_victory"] = players["is_victory"].apply(parse_bool)

    players["hero_id"] = pd.to_numeric(
        players["hero_id"], errors="coerce"
    )

    players = players.dropna(
        subset=[
            "match_id",
            "hero_id",
            "position",
            "is_radiant",
            "is_victory",
        ]
    ).copy()

    players["hero_id"] = players["hero_id"].astype(int)
    players["is_radiant"] = players["is_radiant"].astype(bool)
    players["is_victory"] = players["is_victory"].astype(bool)

    players = players[
        players["position"].isin(POSITIONS)
    ].copy()

    # Each match must have 10 players:
    # 5 Radiant and 5 Dire.
    valid_match_ids = []

    for match_id, group in players.groupby("match_id"):
        if len(group) != 10:
            continue

        if group["account_id"].nunique() != 10:
            continue

        if group["hero_id"].nunique() != 10:
            continue

        if group["is_radiant"].sum() != 5:
            continue

        if group["position"].nunique() != 5:
            continue

        if group.groupby("is_radiant")["position"].nunique().min() != 5:
            continue

        valid_match_ids.append(match_id)

    players = players[
        players["match_id"].isin(valid_match_ids)
    ].copy()

    matches = matches.drop_duplicates(
        subset=["match_id"]
    ).copy()

    matches["start_date_time"] = pd.to_numeric(
        matches["start_date_time"], errors="coerce"
    )

    date_map = matches.set_index("match_id")["start_date_time"]

    players["match_time"] = players["match_id"].map(date_map)

    if players["match_time"].notna().all():
        sort_column = "match_time"
    else:
        sort_column = "match_id"

    print("Valid matches:", players["match_id"].nunique())
    print("Valid player rows:", len(players))

    return players, sort_column


# ============================================================
# BUILD MATCH-LEVEL TRAIN / TEST SPLIT
# ============================================================

def split_match_ids(players, sort_column):
    match_order = (
        players[["match_id", sort_column]]
        .drop_duplicates(subset=["match_id"])
        .sort_values(sort_column)
    )

    match_ids = match_order["match_id"].tolist()

    split_at = int(len(match_ids) * (1.0 - TEST_FRACTION))
    split_at = min(max(split_at, 1), len(match_ids) - 1)

    train_ids = set(match_ids[:split_at])
    test_ids = set(match_ids[split_at:])

    return train_ids, test_ids


# ============================================================
# BUILD EXAMPLES
# ============================================================

def build_examples(players, train_ids, hero_to_index):
    rng = np.random.default_rng(RANDOM_STATE)

    X_train = []
    y_train = []

    X_test = []
    y_test = []

    position_hero_counts = {}

    grouped = {
        match_id: group
        for match_id, group in players.groupby("match_id")
    }

    for match_id, group in grouped.items():
        if len(group) != 10:
            continue

        train_match = match_id in train_ids

        for _, player in group.iterrows():
            candidate = int(player["hero_id"])
            position = player["position"]

            radiant = bool(player["is_radiant"])
            label = int(player["is_victory"])

            own_team = group[
                group["is_radiant"] == radiant
            ]

            enemy_team = group[
                group["is_radiant"] != radiant
            ]

            allies = [
                int(h)
                for h in own_team["hero_id"].tolist()
                if int(h) != candidate
            ]

            enemies = [
                int(h)
                for h in enemy_team["hero_id"].tolist()
            ]

            if candidate not in hero_to_index:
                continue

            feature = build_feature(
                position,
                candidate,
                allies,
                enemies,
                radiant,
                hero_to_index,
            )

            if train_match:
                X_train.append(feature)
                y_train.append(label)

                # One additional partially hidden draft example.
                partial_allies, partial_enemies = (
                    make_partial_context(allies, enemies, rng)
                )

                partial_feature = build_feature(
                    position,
                    candidate,
                    partial_allies,
                    partial_enemies,
                    radiant,
                    hero_to_index,
                )

                X_train.append(partial_feature)
                y_train.append(label)

                key = (position, candidate)

                position_hero_counts[key] = (
                    position_hero_counts.get(key, 0) + 1
                )

            else:
                X_test.append(feature)
                y_test.append(label)

    return (
        np.asarray(X_train, dtype=np.float32),
        np.asarray(y_train, dtype=np.int32),
        np.asarray(X_test, dtype=np.float32),
        np.asarray(y_test, dtype=np.int32),
        position_hero_counts,
    )


# ============================================================
# MAIN
# ============================================================

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("STRATZ POSITION MODEL TRAINING")
    print("=" * 60)

    players, sort_column = load_data()

    train_ids, test_ids = split_match_ids(
        players,
        sort_column,
    )

    train_players = players[
        players["match_id"].isin(train_ids)
    ]

    hero_ids = sorted(
        players["hero_id"].astype(int).unique().tolist()
    )

    hero_to_index = {
        hero: index
        for index, hero in enumerate(hero_ids)
    }

    print("\nTrain matches:", len(train_ids))
    print("Test matches:", len(test_ids))
    print("Heroes:", len(hero_ids))

    (
        X_train,
        y_train,
        X_test,
        y_test,
        position_hero_counts,
    ) = build_examples(
        players,
        train_ids,
        hero_to_index,
    )

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Training or testing dataset is empty.")

    if len(np.unique(y_train)) < 2:
        raise ValueError("Training data contains only one class.")

    if len(np.unique(y_test)) < 2:
        raise ValueError("Test data contains only one class.")

    print("\nTraining examples:", len(X_train))
    print("Testing examples:", len(X_test))
    print("Features per example:", X_train.shape[1])

    print("\nTraining ExtraTrees model...")

    model = ExtraTreesClassifier(
        n_estimators=N_ESTIMATORS,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "log_loss": float(
            log_loss(y_test, probabilities, labels=[0, 1])
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
    }

    print("\n========== TEST RESULTS ==========")
    print(json.dumps(metrics, indent=4))

    print("\n========== HERO COVERAGE ==========")

    coverage = {}

    for position in POSITIONS:
        heroes = {
            hero: count
            for (pos, hero), count in position_hero_counts.items()
            if pos == position
        }

        eligible = sum(
            count >= MIN_POSITION_MATCHES
            for count in heroes.values()
        )

        coverage[position] = {
            "heroes_seen": len(heroes),
            "eligible_heroes": eligible,
        }

        print(
            position,
            "| heroes:", len(heroes),
            "| eligible:", eligible,
        )

    artifact = {
        "model": model,
        "hero_ids": hero_ids,
        "hero_to_index": hero_to_index,
        "position_hero_counts": position_hero_counts,
        "positions": POSITIONS,
        "min_position_matches": MIN_POSITION_MATCHES,
        "feature_version": 1,
        "feature_description": [
            "position_one_hot",
            "candidate_hero_one_hot",
            "allied_heroes_multi_hot",
            "enemy_heroes_multi_hot",
            "known_ally_count",
            "known_enemy_count",
            "is_radiant",
        ],
        "metrics": metrics,
        "train_matches": len(train_ids),
        "test_matches": len(test_ids),
    }

    joblib.dump(artifact, MODEL_PATH)

    info = {
        "dataset": str(PLAYERS_PATH),
        "model": str(MODEL_PATH),
        "train_matches": len(train_ids),
        "test_matches": len(test_ids),
        "training_examples": len(X_train),
        "testing_examples": len(X_test),
        "hero_count": len(hero_ids),
        "feature_count": int(X_train.shape[1]),
        "metrics": metrics,
        "coverage": coverage,
        "notes": [
            "Train/test split is performed by match ID.",
            "No match appears in both train and test.",
            "Training includes randomly masked draft contexts.",
            "Test metrics use complete draft contexts.",
            "Position-specific hero eligibility is enforced separately.",
            "Predicted probabilities are estimates, not guarantees.",
        ],
    }

    with INFO_PATH.open("w", encoding="utf-8") as file:
        json.dump(info, file, indent=4)

    print("\nMODEL SAVED:", MODEL_PATH)
    print("INFO SAVED:", INFO_PATH)
    print("\nTRAINING COMPLETE")


if __name__ == "__main__":
    main()
