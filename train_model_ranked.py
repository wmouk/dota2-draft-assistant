from pathlib import Path
import json
import math
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import KFold

DATA_PATH = Path("data/matches_all_pick_ranked.csv")
MODEL_DIR = Path("models")
BASELINE_MODEL_PATH = MODEL_DIR / "draft_model_ranked_baseline.joblib"
IMPROVED_MODEL_PATH = MODEL_DIR / "draft_model_ranked.joblib"
INFO_PATH = MODEL_DIR / "ranked_model_info.json"

EXPECTED_GAME_MODE = 22
EXPECTED_LOBBY_TYPE = 7
TEST_FRACTION = 0.20
SMOOTHING = 10.0
N_FOLDS = 5
RANDOM_STATE = 42


def parse_team(value):
    """Parse OpenDota hero lists, stored as comma-separated strings."""
    if isinstance(value, (list, tuple, np.ndarray)):
        values = value
    elif pd.isna(value):
        return []
    else:
        values = str(value).split(",")

    result = []
    for item in values:
        try:
            hero_id = int(item)
            if hero_id > 0:
                result.append(hero_id)
        except (TypeError, ValueError):
            continue
    return result


def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    required = {"match_id", "radiant_team", "dire_team", "radiant_win"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {sorted(missing)}")

    if "game_mode" in df.columns:
        df = df[df["game_mode"] == EXPECTED_GAME_MODE]
    if "lobby_type" in df.columns:
        df = df[df["lobby_type"] == EXPECTED_LOBBY_TYPE]

    df = df.drop_duplicates(subset=["match_id"]).copy()
    df["radiant_team_parsed"] = df["radiant_team"].apply(parse_team)
    df["dire_team_parsed"] = df["dire_team"].apply(parse_team)

    valid_rows = []
    for idx, row in df.iterrows():
        radiant = row["radiant_team_parsed"]
        dire = row["dire_team_parsed"]
        win = row["radiant_win"]

        # OpenDota CSV stores radiant_win as integer 0/1, not bool.
        # Accept booleans, numeric 0/1, and common string representations.
        parsed_win = None
        if isinstance(win, (bool, np.bool_)):
            parsed_win = bool(win)
        elif isinstance(win, (int, np.integer)) and int(win) in (0, 1):
            parsed_win = bool(int(win))
        elif isinstance(win, (float, np.floating)) and not pd.isna(win) and float(win) in (0.0, 1.0):
            parsed_win = bool(int(win))
        elif isinstance(win, str):
            normalized = win.strip().lower()
            if normalized in {"true", "1", "yes"}:
                parsed_win = True
            elif normalized in {"false", "0", "no"}:
                parsed_win = False

        if (
            len(radiant) == 5
            and len(set(radiant)) == 5
            and len(dire) == 5
            and len(set(dire)) == 5
            and not (set(radiant) & set(dire))
            and parsed_win is not None
        ):
            valid_rows.append((idx, radiant, dire, parsed_win))

    if not valid_rows:
        raise ValueError("No valid matches remained after validation.")

    clean = df.loc[[item[0] for item in valid_rows]].copy()
    clean["radiant_team_parsed"] = [item[1] for item in valid_rows]
    clean["dire_team_parsed"] = [item[2] for item in valid_rows]
    clean["radiant_win"] = [item[3] for item in valid_rows]

    # Use actual match time where available; otherwise use match_id as a
    # stable chronological proxy.
    sort_column = "start_time" if "start_time" in clean.columns else "match_id"
    clean = clean.sort_values(sort_column).reset_index(drop=True)

    return clean


def split_temporally(df):
    split_at = int(len(df) * (1.0 - TEST_FRACTION))
    split_at = min(max(split_at, 1), len(df) - 1)
    train_df = df.iloc[:split_at].copy()
    test_df = df.iloc[split_at:].copy()
    return train_df, test_df


def build_pair_statistics(matches, labels, hero_to_index, smoothing=SMOOTHING):
    """
    Build smoothed team-synergy and directed matchup win rates.
    Statistics are computed only from the matches passed to this function.
    """
    n = len(hero_to_index)
    synergy_wins = np.zeros((n, n), dtype=np.float64)
    synergy_counts = np.zeros((n, n), dtype=np.float64)
    counter_wins = np.zeros((n, n), dtype=np.float64)
    counter_counts = np.zeros((n, n), dtype=np.float64)

    for (radiant, dire), radiant_win in zip(matches, labels):
        radiant_result = float(radiant_win)
        dire_result = 1.0 - radiant_result

        r_idx = [hero_to_index[h] for h in radiant]
        d_idx = [hero_to_index[h] for h in dire]

        for team_indices, result in ((r_idx, radiant_result), (d_idx, dire_result)):
            for a_pos in range(len(team_indices)):
                for b_pos in range(a_pos + 1, len(team_indices)):
                    a, b = team_indices[a_pos], team_indices[b_pos]
                    synergy_wins[a, b] += result
                    synergy_wins[b, a] += result
                    synergy_counts[a, b] += 1
                    synergy_counts[b, a] += 1

        # Directed matchup: row hero's side versus column hero's side.
        for r in r_idx:
            for d in d_idx:
                counter_wins[r, d] += radiant_result
                counter_counts[r, d] += 1
                counter_wins[d, r] += dire_result
                counter_counts[d, r] += 1

    synergy_rates = (synergy_wins + smoothing * 0.5) / (synergy_counts + smoothing)
    counter_rates = (counter_wins + smoothing * 0.5) / (counter_counts + smoothing)

    return {
        "synergy_rates": synergy_rates,
        "synergy_counts": synergy_counts,
        "counter_rates": counter_rates,
        "counter_counts": counter_counts,
    }


def team_synergy(team, stats, hero_to_index):
    indices = [hero_to_index[h] for h in team]
    values = [
        stats["synergy_rates"][indices[i], indices[j]]
        for i in range(len(indices))
        for j in range(i + 1, len(indices))
    ]
    return float(np.mean(values)) if values else 0.5


def directed_counter(own_team, enemy_team, stats, hero_to_index):
    own = [hero_to_index[h] for h in own_team]
    enemy = [hero_to_index[h] for h in enemy_team]
    values = [stats["counter_rates"][a, b] for a in own for b in enemy]
    return float(np.mean(values)) if values else 0.5


def encode_one_hot(radiant, dire, hero_to_index):
    n = len(hero_to_index)
    features = np.zeros(2 * n, dtype=np.float32)
    for hero in radiant:
        features[hero_to_index[hero]] = 1.0
    for hero in dire:
        features[n + hero_to_index[hero]] = 1.0
    return features


def encode_improved(radiant, dire, hero_to_index, stats):
    base = encode_one_hot(radiant, dire, hero_to_index)
    extra = np.array(
        [
            team_synergy(radiant, stats, hero_to_index),
            team_synergy(dire, stats, hero_to_index),
            directed_counter(radiant, dire, stats, hero_to_index),
            directed_counter(dire, radiant, stats, hero_to_index),
        ],
        dtype=np.float32,
    )
    return np.concatenate([base, extra])


def mirror_features(features, n, improved):
    """Swap Radiant and Dire feature blocks and side-specific summary values."""
    mirrored = features.copy()
    mirrored[:n] = features[n:2 * n]
    mirrored[n:2 * n] = features[:n]
    if improved:
        # [Radiant synergy, Dire synergy, Radiant-vs-Dire, Dire-vs-Radiant]
        mirrored[2 * n:] = features[2 * n:][[1, 0, 3, 2]]
    return mirrored


def make_augmented(X, y, n, improved):
    X_mirror = np.vstack([mirror_features(row, n, improved) for row in X])
    return np.vstack([X, X_mirror]), np.concatenate([y, 1 - y])


def make_cross_fitted_training_features(train_matches, train_labels, hero_to_index):
    n = len(hero_to_index)
    matches = list(train_matches)
    labels = np.asarray(train_labels, dtype=np.int32)
    X = np.zeros((len(matches), 2 * n + 4), dtype=np.float32)

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    for fold_number, (fit_indices, holdout_indices) in enumerate(kf.split(matches), start=1):
        fit_matches = [matches[i] for i in fit_indices]
        fit_labels = labels[fit_indices]
        stats = build_pair_statistics(fit_matches, fit_labels, hero_to_index)

        for i in holdout_indices:
            radiant, dire = matches[i]
            X[i] = encode_improved(radiant, dire, hero_to_index, stats)

        print(f"Prepared cross-fitted features: fold {fold_number}/{N_FOLDS}")

    return X


def calculate_metrics(model, X, y):
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "log_loss": float(log_loss(y, probabilities, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, probabilities)) if len(np.unique(y)) == 2 else None,
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    train_df, test_df = split_temporally(df)

    all_heroes = sorted(
        {
            hero
            for team in df["radiant_team_parsed"].tolist() + df["dire_team_parsed"].tolist()
            for hero in team
        }
    )
    hero_to_index = {hero: i for i, hero in enumerate(all_heroes)}
    n = len(all_heroes)

    train_matches = list(zip(train_df["radiant_team_parsed"], train_df["dire_team_parsed"]))
    test_matches = list(zip(test_df["radiant_team_parsed"], test_df["dire_team_parsed"]))
    y_train = train_df["radiant_win"].astype(int).to_numpy()
    y_test = test_df["radiant_win"].astype(int).to_numpy()

    print(f"\nValid matches: {len(df)}")
    print(f"Training matches: {len(train_df)}")
    print(f"Testing matches: {len(test_df)}")
    print(f"Heroes represented: {n}")
    print("Training baseline model (one-hot hero picks)...")

    X_train_base = np.vstack(
        [encode_one_hot(r, d, hero_to_index) for r, d in train_matches]
    )
    X_test_base = np.vstack(
        [encode_one_hot(r, d, hero_to_index) for r, d in test_matches]
    )
    X_train_base_aug, y_train_aug = make_augmented(X_train_base, y_train, n, improved=False)

    baseline = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    baseline.fit(X_train_base_aug, y_train_aug)
    baseline_metrics = calculate_metrics(baseline, X_test_base, y_test)
    joblib.dump(
        {
            "model": baseline,
            "hero_ids": all_heroes,
            "feature_version": 1,
            "feature_names": [f"radiant_hero_{h}" for h in all_heroes]
            + [f"dire_hero_{h}" for h in all_heroes],
        },
        BASELINE_MODEL_PATH,
    )

    print("Training improved model (synergy + directed counterpicks)...")
    X_train_improved = make_cross_fitted_training_features(
        train_matches, y_train, hero_to_index
    )

    full_train_stats = build_pair_statistics(train_matches, y_train, hero_to_index)
    X_test_improved = np.vstack(
        [
            encode_improved(r, d, hero_to_index, full_train_stats)
            for r, d in test_matches
        ]
    )
    X_train_improved_aug, y_train_improved_aug = make_augmented(
        X_train_improved, y_train, n, improved=True
    )

    improved = RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    improved.fit(X_train_improved_aug, y_train_improved_aug)
    improved_metrics = calculate_metrics(improved, X_test_improved, y_test)

    feature_names = (
        [f"radiant_hero_{h}" for h in all_heroes]
        + [f"dire_hero_{h}" for h in all_heroes]
        + [
            "radiant_team_synergy",
            "dire_team_synergy",
            "radiant_vs_dire_matchup",
            "dire_vs_radiant_matchup",
        ]
    )

    joblib.dump(
        {
            "model": improved,
            "hero_ids": all_heroes,
            "pair_statistics": full_train_stats,
            "feature_version": 2,
            "feature_names": feature_names,
        },
        IMPROVED_MODEL_PATH,
    )

    info = {
        "dataset": str(DATA_PATH),
        "game_mode": EXPECTED_GAME_MODE,
        "lobby_type": EXPECTED_LOBBY_TYPE,
        "total_valid_matches": int(len(df)),
        "train_matches": int(len(train_df)),
        "test_matches": int(len(test_df)),
        "hero_count": int(n),
        "split_method": "chronological 80/20 split using start_time, or match_id if start_time is unavailable",
        "baseline_metrics": baseline_metrics,
        "improved_metrics": improved_metrics,
        "improvement": {
            "accuracy_delta": improved_metrics["accuracy"] - baseline_metrics["accuracy"],
            "log_loss_delta": improved_metrics["log_loss"] - baseline_metrics["log_loss"],
            "roc_auc_delta": (
                improved_metrics["roc_auc"] - baseline_metrics["roc_auc"]
                if improved_metrics["roc_auc"] is not None and baseline_metrics["roc_auc"] is not None
                else None
            ),
        },
        "feature_version": 2,
        "notes": [
            "Both models use exactly the same temporal train/test split.",
            "Improved training pair statistics are cross-fitted to reduce target leakage.",
            "Test pair statistics are computed from training matches only.",
            "Predicted probabilities are statistical estimates, not causal guarantees.",
        ],
    }

    with INFO_PATH.open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=4)

    print("\n========== RESULTS ==========")
    print("Baseline:", json.dumps(baseline_metrics, indent=2))
    print("Improved:", json.dumps(improved_metrics, indent=2))
    print("Improvement:", json.dumps(info["improvement"], indent=2))
    print(f"\nBaseline model saved: {BASELINE_MODEL_PATH}")
    print(f"Improved model saved: {IMPROVED_MODEL_PATH}")
    print(f"Metrics saved: {INFO_PATH}")
    print("\nThe existing app.py and models/draft_model.joblib were NOT changed.")


if __name__ == "__main__":
    main()
