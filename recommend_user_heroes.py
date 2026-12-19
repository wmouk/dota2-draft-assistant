import argparse
import json
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "draft_model_ranked.joblib"
PROFILE_TEMPLATE = ROOT / "data" / "users" / "{account_id}" / "profile" / "player_{account_id}_hero_stats.csv"
HERO_NAMES_PATH = ROOT / "data" / "hero_names.json"

# The global model evaluates draft strength. Personal history adjusts the ranking.
GLOBAL_WEIGHT = 0.80
PERSONAL_WEIGHT = 0.20


def load_hero_names():
    with HERO_NAMES_PATH.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    return {
        int(hero["id"]): hero["localized_name"]
        for hero in raw.values()
    }


def parse_hero_ids(value):
    if not value.strip():
        return []
    try:
        return [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Hero IDs must be comma-separated numbers, for example: 1,2,3"
        ) from exc


def team_synergy(hero_ids, synergy_rates, hero_to_index):
    pairs = list(combinations(hero_ids, 2))
    if not pairs:
        return 0.5

    values = [
        synergy_rates[hero_to_index[a], hero_to_index[b]]
        for a, b in pairs
    ]
    return float(np.mean(values))


def directed_counter_rate(radiant_ids, dire_ids, counter_rates, hero_to_index):
    if not radiant_ids or not dire_ids:
        return 0.5

    values = [
        counter_rates[hero_to_index[radiant], hero_to_index[dire]]
        for radiant in radiant_ids
        for dire in dire_ids
    ]
    return float(np.mean(values))


def encode_draft(radiant_ids, dire_ids, artifact, hero_to_index):
    hero_ids = artifact["hero_ids"]
    hero_count = len(hero_ids)

    features = np.zeros(2 * hero_count, dtype=np.float32)

    for hero_id in radiant_ids:
        features[hero_to_index[hero_id]] = 1.0

    for hero_id in dire_ids:
        features[hero_count + hero_to_index[hero_id]] = 1.0

    stats = artifact["pair_statistics"]
    radiant_synergy = team_synergy(
        radiant_ids, stats["synergy_rates"], hero_to_index
    )
    dire_synergy = team_synergy(
        dire_ids, stats["synergy_rates"], hero_to_index
    )
    radiant_vs_dire = directed_counter_rate(
        radiant_ids, dire_ids, stats["counter_rates"], hero_to_index
    )
    dire_vs_radiant = directed_counter_rate(
        dire_ids, radiant_ids, stats["counter_rates"], hero_to_index
    )

    extra_features = np.array(
        [
            radiant_synergy,
            dire_synergy,
            radiant_vs_dire,
            dire_vs_radiant,
        ],
        dtype=np.float32,
    )

    return np.concatenate([features, extra_features]).reshape(1, -1)


def load_personal_stats(account_id):
    profile_path = Path(str(PROFILE_TEMPLATE).format(account_id=account_id))
    if not profile_path.exists():
        raise FileNotFoundError(
            f"Personal hero statistics not found: {profile_path}\n"
            f"Run prepare_user.py first to collect and process this player's data."
        )

    data = pd.read_csv(profile_path)

    required = {"hero_id", "games", "wins", "adjusted_winrate"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Profile CSV is missing columns: {sorted(missing)}")

    data["hero_id"] = data["hero_id"].astype(int)
    data = data.drop_duplicates(subset=["hero_id"], keep="last")
    data = data.set_index("hero_id")

    total_games = float(data["games"].sum())
    overall_wr = (
        float(data["wins"].sum()) / total_games
        if total_games > 0
        else 0.50
    )

    return data, overall_wr


def personal_hero_score(hero_id, personal_stats, overall_wr):
    if hero_id not in personal_stats.index:
        return overall_wr, 0

    row = personal_stats.loc[hero_id]
    games = int(row["games"])
    adjusted_wr = float(row["adjusted_winrate"]) / 100.0

    if not np.isfinite(adjusted_wr):
        adjusted_wr = overall_wr

    return adjusted_wr, games


def recommend(
    account_id,
    radiant_ids,
    dire_ids,
    target_team,
    top_n=5,
):
    if target_team not in {"radiant", "dire"}:
        raise ValueError("target_team must be 'radiant' or 'dire'.")

    if len(radiant_ids) > 5 or len(dire_ids) > 5:
        raise ValueError("A Dota team cannot have more than 5 selected heroes.")

    if len(radiant_ids) >= 5 if target_team == "radiant" else len(dire_ids) >= 5:
        raise ValueError(f"{target_team.capitalize()} already has 5 heroes.")

    if len(set(radiant_ids)) != len(radiant_ids):
        raise ValueError("Radiant contains duplicate hero IDs.")
    if len(set(dire_ids)) != len(dire_ids):
        raise ValueError("Dire contains duplicate hero IDs.")

    overlap = set(radiant_ids) & set(dire_ids)
    if overlap:
        raise ValueError(f"The same hero cannot be on both teams: {sorted(overlap)}")

    artifact = joblib.load(MODEL_PATH)
    if artifact.get("feature_version") != 2:
        raise ValueError("Unsupported model feature version.")

    model = artifact["model"]
    hero_ids = [int(hero_id) for hero_id in artifact["hero_ids"]]
    hero_to_index = {hero_id: index for index, hero_id in enumerate(hero_ids)}

    selected_ids = set(radiant_ids) | set(dire_ids)
    unknown_ids = selected_ids - set(hero_to_index)
    if unknown_ids:
        raise ValueError(
            f"These selected hero IDs are not supported by the model: {sorted(unknown_ids)}"
        )

    personal_stats, overall_wr = load_personal_stats(account_id)
    hero_names = load_hero_names()

    results = []

    for candidate_id in hero_ids:
        if candidate_id in selected_ids:
            continue

        candidate_radiant = list(radiant_ids)
        candidate_dire = list(dire_ids)

        if target_team == "radiant":
            candidate_radiant.append(candidate_id)
        else:
            candidate_dire.append(candidate_id)

        features = encode_draft(
            candidate_radiant,
            candidate_dire,
            artifact,
            hero_to_index,
        )

        radiant_win_probability = float(model.predict_proba(features)[0][1])
        global_score = (
            radiant_win_probability
            if target_team == "radiant"
            else 1.0 - radiant_win_probability
        )

        personal_score, games = personal_hero_score(
            candidate_id, personal_stats, overall_wr
        )

        final_score = (
            GLOBAL_WEIGHT * global_score
            + PERSONAL_WEIGHT * personal_score
        )

        results.append(
            {
                "hero_id": candidate_id,
                "hero": hero_names.get(candidate_id, f"Hero {candidate_id}"),
                "global_score": global_score,
                "personal_score": personal_score,
                "games": games,
                "final_score": final_score,
            }
        )

    results.sort(key=lambda item: item["final_score"], reverse=True)
    return results[:top_n], overall_wr


def main():
    parser = argparse.ArgumentParser(
        description="Personalized Dota 2 hero recommendations using the ranked draft model."
    )
    parser.add_argument("--account-id", required=True, type=int)
    parser.add_argument(
        "--radiant",
        default="",
        help="Comma-separated Radiant hero IDs, e.g. 1,2,3,4",
    )
    parser.add_argument(
        "--dire",
        default="",
        help="Comma-separated Dire hero IDs, e.g. 5,6,7,8,9",
    )
    parser.add_argument(
        "--team",
        choices=["radiant", "dire"],
        required=True,
        help="Which team is receiving the recommendation.",
    )
    parser.add_argument("--top", type=int, default=5)

    args = parser.parse_args()

    radiant_ids = parse_hero_ids(args.radiant)
    dire_ids = parse_hero_ids(args.dire)

    if args.top < 1:
        parser.error("--top must be at least 1")

    try:
        recommendations, overall_wr = recommend(
            account_id=args.account_id,
            radiant_ids=radiant_ids,
            dire_ids=dire_ids,
            target_team=args.team,
            top_n=args.top,
        )
    except (FileNotFoundError, ValueError, KeyError) as error:
        parser.error(str(error))

    print()
    print("PERSONALIZED DOTA 2 HERO RECOMMENDATIONS")
    print("=" * 58)
    print(f"Account ID: {args.account_id}")
    print(f"Team: {args.team.capitalize()}")
    print(f"Personal overall win rate: {overall_wr * 100:.1f}%")
    print(f"Radiant picks: {radiant_ids or 'none'}")
    print(f"Dire picks: {dire_ids or 'none'}")
    print()
    print(
        f"Scoring: {GLOBAL_WEIGHT:.0%} global draft model + "
        f"{PERSONAL_WEIGHT:.0%} personal performance"
    )
    print("-" * 58)

    for rank, item in enumerate(recommendations, start=1):
        print(
            f"{rank:>2}. {item['hero']:<22} "
            f"Score {item['final_score'] * 100:5.1f}% | "
            f"Draft {item['global_score'] * 100:5.1f}% | "
            f"Personal {item['personal_score'] * 100:5.1f}% | "
            f"Games {item['games']}"
        )

    print("-" * 58)
    print(
        "Draft = model-estimated chance for the selected team to win "
        "after adding this hero."
    )
    print(
        "Personal = adjusted win rate from the player's history; "
        "heroes without history use the player's overall win rate."
    )
    print(
        "The final score is a ranking score, not a calibrated probability "
        "of winning."
    )


if __name__ == "__main__":
    main()
