import argparse
import json
from pathlib import Path

import pandas as pd
import requests


def parse_bool(series):
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})




def load_hero_names():
    import json
    from pathlib import Path

    cache_file = (
        Path(__file__).resolve().parent
        / "data"
        / "hero_names.json"
    )

    with cache_file.open("r", encoding="utf-8") as file:
        heroes = json.load(file)

    return {
        int(item["id"]): item["localized_name"]
        for item in heroes.values()
    }



def build_profile(input_path, account_id, output_dir):
    df = pd.read_csv(input_path)

    required = {"account_id", "hero_id", "player_win", "match_id", "start_time", "lobby_type"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    df["account_id"] = pd.to_numeric(df["account_id"], errors="coerce")
    df["hero_id"] = pd.to_numeric(df["hero_id"], errors="coerce")
    df["start_time"] = pd.to_numeric(df["start_time"], errors="coerce")
    df["lobby_type"] = pd.to_numeric(df["lobby_type"], errors="coerce")
    df["player_win"] = parse_bool(df["player_win"])

    player = df[df["account_id"] == account_id].copy()
    if player.empty:
        raise ValueError(
            f"No matches found for account_id={account_id} in {input_path}. "
            "Collect that player's match data first."
        )

    # Keep one row per player's match in case the source contains duplicates.
    player = player.dropna(subset=["match_id", "hero_id"])
    player = player.sort_values("start_time").drop_duplicates("match_id", keep="last")
    player["is_ranked"] = player["lobby_type"].eq(7)

    total_games = int(len(player))
    total_wins = int(player["player_win"].sum())
    overall_wr = total_wins / total_games if total_games else 0.0

    # Recent form is relative to the newest match in this player's collected history.
    newest_timestamp = player["start_time"].max()
    recent_cutoff = newest_timestamp - 90 * 24 * 60 * 60
    recent = player[player["start_time"] >= recent_cutoff]
    recent_20 = player.tail(20)

    names = load_hero_names()

    rows = []
    for hero_id, group in player.groupby("hero_id"):
        games = int(len(group))
        wins = int(group["player_win"].sum())
        ranked = group[group["is_ranked"]]
        ranked_games = int(len(ranked))
        ranked_wins = int(ranked["player_win"].sum())

        # Empirical-Bayes-style shrinkage toward this player's overall win rate.
        # The prior strength of 10 prevents tiny samples from dominating the ranking.
        adjusted_wr = (wins + 10 * overall_wr) / (games + 10)

        recent_group = recent[recent["hero_id"] == hero_id]
        recent_games = int(len(recent_group))
        recent_wins = int(recent_group["player_win"].sum())

        last_played = group["start_time"].max()
        rows.append({
            "hero_id": int(hero_id),
            "hero": names.get(int(hero_id), f"Unknown hero {int(hero_id)}"),
            "games": games,
            "wins": wins,
            "losses": games - wins,
            "winrate": round(100 * wins / games, 1),
            "adjusted_winrate": round(100 * adjusted_wr, 1),
            "ranked_games": ranked_games,
            "ranked_wins": ranked_wins,
            "ranked_winrate": round(100 * ranked_wins / ranked_games, 1) if ranked_games else None,
            "recent_90d_games": recent_games,
            "recent_90d_wins": recent_wins,
            "recent_90d_winrate": round(100 * recent_wins / recent_games, 1) if recent_games else None,
            "last_played": pd.to_datetime(last_played, unit="s", utc=True).strftime("%Y-%m-%d")
            if pd.notna(last_played) else None,
        })

    hero_stats = pd.DataFrame(rows)
    hero_stats = hero_stats.sort_values(
        ["adjusted_winrate", "games"], ascending=[False, False]
    ).reset_index(drop=True)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"player_{account_id}_hero_stats.csv"
    json_path = output_dir / f"player_{account_id}_profile.json"
    hero_stats.to_csv(csv_path, index=False)

    profile = {
        "account_id": int(account_id),
        "matches_analyzed": total_games,
        "wins": total_wins,
        "losses": total_games - total_wins,
        "overall_winrate": round(100 * overall_wr, 2),
        "ranked_matches": int(player["is_ranked"].sum()),
        "ranked_wins": int(player.loc[player["is_ranked"], "player_win"].sum()),
        "ranked_winrate": round(
            100 * player.loc[player["is_ranked"], "player_win"].mean(), 2
        ) if player["is_ranked"].any() else None,
        "unique_heroes": int(player["hero_id"].nunique()),
        "recent_90d_matches": int(len(recent)),
        "recent_90d_winrate": round(100 * recent["player_win"].mean(), 2) if len(recent) else None,
        "last_20_matches": int(len(recent_20)),
        "last_20_winrate": round(100 * recent_20["player_win"].mean(), 2) if len(recent_20) else None,
        "hero_stats_file": csv_path.name,
        "method": {
            "adjusted_winrate": "shrinkage toward the player's overall win rate",
            "prior_strength": 10,
            "recent_window_days": 90,
            "note": "Descriptive profile only; not yet the final draft recommendation score."
        }
    }

    json_path.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Account ID: {account_id}")
    print(f"Matches analyzed: {total_games}")
    print(f"Overall win rate: {profile['overall_winrate']}%")
    print(f"Ranked matches: {profile['ranked_matches']}")
    print(f"Unique heroes: {profile['unique_heroes']}")
    print(f"Recent 90-day matches: {profile['recent_90d_matches']}")
    print()
    print("TOP 15 HEROES BY ADJUSTED WIN RATE:")
    print(hero_stats[[
        "hero", "games", "winrate", "adjusted_winrate",
        "ranked_games", "ranked_winrate", "last_played"
    ]].head(15).to_string(index=False))
    print()
    print(f"Saved: {csv_path}")
    print(f"Saved: {json_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Build a personalized Dota 2 player profile from OpenDota match-player data."
    )
    parser.add_argument("--account-id", type=int, required=True, help="OpenDota account ID")
    parser.add_argument(
        "--input", default="data/personal_match_players.csv",
        help="CSV containing player rows from detailed matches"
    )
    parser.add_argument("--output-dir", default="data/profiles", help="Output directory")
    args = parser.parse_args()
    build_profile(args.input, args.account_id, args.output_dir)


if __name__ == "__main__":
    main()
