"""
Collect per-player match data from OpenDota for matches already stored in data/matches.csv.

This is deliberately separate from collect_data.py:
- collect_data.py remains the lightweight draft collector used by the current model.
- this script fetches parsed match details and stores player-level lane/economy statistics.
- it does NOT change or overwrite data/matches.csv.

Usage:
    python collect_player_data.py --limit 300
    python collect_player_data.py --limit 1000
    python collect_player_data.py --limit 5000

If some matches were not parsed by OpenDota, retry them later with:
    python collect_player_data.py --limit 500 --retry-unparsed
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://api.opendota.com/api"
MATCHES_FILE = Path("data/matches.csv")
PLAYERS_FILE = Path("data/match_players.csv")
STATUS_FILE = Path("data/match_details_status.csv")

PLAYER_COLUMNS = [
    "match_id",
    "player_slot",
    "is_radiant",
    "hero_id",
    "lane",
    "lane_role",
    "is_roaming",
    "gold_per_min",
    "xp_per_min",
    "last_hits",
    "denies",
    "net_worth",
    "level",
    "kills",
    "deaths",
    "assists",
    "duration",
    "start_time",
    "game_mode",
    "lobby_type",
    "average_rank",
]

STATUS_COLUMNS = ["match_id", "status", "reason"]


def as_int(value):
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def as_bool(value):
    if isinstance(value, bool):
        return value
    if value in (0, 1):
        return bool(value)
    return None


def request_match(session, match_id, max_retries=4):
    url = f"{BASE_URL}/matches/{match_id}"

    for attempt in range(max_retries):
        try:
            response = session.get(url, timeout=40)

            if response.status_code == 429:
                wait = min(60, 15 * (attempt + 1))
                print(f"Rate limited on match {match_id}; waiting {wait}s")
                time.sleep(wait)
                continue

            response.raise_for_status()
            payload = response.json()

            if not isinstance(payload, dict):
                return None, "unexpected_response"

            return payload, None

        except requests.RequestException as exc:
            if attempt == max_retries - 1:
                return None, str(exc)

            wait = 5 * (attempt + 1)
            print(f"Request error for {match_id}: {exc}; retrying in {wait}s")
            time.sleep(wait)

        except ValueError:
            return None, "invalid_json"

    return None, "max_retries_exceeded"


def load_ids(path, column):
    if not path.exists():
        return set()

    try:
        df = pd.read_csv(path)
        if column not in df.columns:
            return set()
        return set(pd.to_numeric(df[column], errors="coerce").dropna().astype("int64"))
    except (pd.errors.EmptyDataError, OSError):
        return set()


def append_rows(path, rows, columns):
    if not rows:
        return

    df = pd.DataFrame(rows, columns=columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    df.to_csv(path, mode="a", header=write_header, index=False)


def main():
    parser = argparse.ArgumentParser(
        description="Fetch parsed player-level details for matches in data/matches.csv."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=300,
        help="Maximum number of not-yet-processed matches to request (default: 300).",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=1.1,
        help="Delay between API requests in seconds (default: 1.1).",
    )
    parser.add_argument(
        "--retry-unparsed",
        action="store_true",
        help="Retry matches previously marked as unparsed by OpenDota.",
    )
    args = parser.parse_args()

    if not MATCHES_FILE.exists():
        raise FileNotFoundError(
            f"{MATCHES_FILE} not found. Run collect_data.py first."
        )

    matches = pd.read_csv(MATCHES_FILE)
    if "match_id" not in matches.columns:
        raise ValueError("data/matches.csv must contain a match_id column.")

    matches["match_id"] = pd.to_numeric(matches["match_id"], errors="coerce")
    matches = matches.dropna(subset=["match_id"]).copy()
    matches["match_id"] = matches["match_id"].astype("int64")

    processed_ids = load_ids(STATUS_FILE, "match_id")
    player_match_ids = load_ids(PLAYERS_FILE, "match_id")
    processed_ids |= player_match_ids

    # If requested, allow previously unparsed matches to be retried.
    if args.retry_unparsed and STATUS_FILE.exists():
        status_df = pd.read_csv(STATUS_FILE)
        if {"match_id", "status"}.issubset(status_df.columns):
            unparsed_ids = set(
                pd.to_numeric(
                    status_df.loc[status_df["status"] == "unparsed", "match_id"],
                    errors="coerce",
                ).dropna().astype("int64")
            )
            processed_ids -= unparsed_ids

    candidates = matches[~matches["match_id"].isin(processed_ids)]
    candidates = candidates.drop_duplicates(subset=["match_id"]).head(args.limit)

    if candidates.empty:
        print("No unprocessed matches found.")
        print("Use --retry-unparsed if you want to retry matches without parsed player data.")
        return

    session = requests.Session()
    session.headers.update({"User-Agent": "Dota2-Draft-Assistant/1.0"})

    player_rows = []
    status_rows = []
    parsed_count = 0
    unparsed_count = 0
    failed_count = 0

    print(f"Fetching detailed player data for {len(candidates)} matches...")

    for index, (_, match_row) in enumerate(candidates.iterrows(), start=1):
        match_id = int(match_row["match_id"])
        payload, error = request_match(session, match_id)

        if error:
            status_rows.append({
                "match_id": match_id,
                "status": "failed",
                "reason": error[:250],
            })
            failed_count += 1
        else:
            players = payload.get("players")

            if not isinstance(players, list) or len(players) != 10:
                status_rows.append({
                    "match_id": match_id,
                    "status": "unparsed",
                    "reason": "OpenDota did not return exactly 10 parsed players",
                })
                unparsed_count += 1
            else:
                valid_players = 0

                for player in players:
                    player_slot = as_int(player.get("player_slot"))
                    hero_id = as_int(player.get("hero_id"))

                    if player_slot is None or hero_id is None or hero_id <= 0:
                        continue

                    is_radiant = player_slot < 128

                    player_rows.append({
                        "match_id": match_id,
                        "player_slot": player_slot,
                        "is_radiant": is_radiant,
                        "hero_id": hero_id,
                        "lane": as_int(player.get("lane")),
                        "lane_role": as_int(player.get("lane_role")),
                        "is_roaming": as_bool(player.get("is_roaming")),
                        "gold_per_min": as_int(player.get("gold_per_min")),
                        "xp_per_min": as_int(player.get("xp_per_min")),
                        "last_hits": as_int(player.get("last_hits")),
                        "denies": as_int(player.get("denies")),
                        "net_worth": as_int(player.get("net_worth")),
                        "level": as_int(player.get("level")),
                        "kills": as_int(player.get("kills")),
                        "deaths": as_int(player.get("deaths")),
                        "assists": as_int(player.get("assists")),
                        "duration": as_int(payload.get("duration")),
                        "start_time": as_int(payload.get("start_time")),
                        "game_mode": as_int(payload.get("game_mode")),
                        "lobby_type": as_int(payload.get("lobby_type")),
                        "average_rank": as_int(payload.get("average_rank")),
                    })
                    valid_players += 1

                if valid_players == 10:
                    status_rows.append({
                        "match_id": match_id,
                        "status": "parsed",
                        "reason": "",
                    })
                    parsed_count += 1
                else:
                    # Do not keep partial match rows: roles need all ten players.
                    player_rows = [
                        row for row in player_rows if row["match_id"] != match_id
                    ]
                    status_rows.append({
                        "match_id": match_id,
                        "status": "unparsed",
                        "reason": f"Only {valid_players}/10 valid player records",
                    })
                    unparsed_count += 1

        # Save progress regularly so an interruption does not discard the whole run.
        if index % 20 == 0:
            append_rows(PLAYERS_FILE, player_rows, PLAYER_COLUMNS)
            append_rows(STATUS_FILE, status_rows, STATUS_COLUMNS)
            player_rows.clear()
            status_rows.clear()
            print(
                f"Processed {index}/{len(candidates)} | "
                f"parsed={parsed_count}, unparsed={unparsed_count}, failed={failed_count}"
            )

        time.sleep(max(0.0, args.pause))

    append_rows(PLAYERS_FILE, player_rows, PLAYER_COLUMNS)
    append_rows(STATUS_FILE, status_rows, STATUS_COLUMNS)

    print("\nFinished.")
    print(f"Matches processed: {len(candidates)}")
    print(f"Parsed matches: {parsed_count}")
    print(f"Unparsed matches: {unparsed_count}")
    print(f"Failed requests: {failed_count}")
    print(f"Player data: {PLAYERS_FILE}")
    print(f"Processing status: {STATUS_FILE}")
    print("\nNote: lane_role describes the lane (safe/mid/offlane/jungle),")
    print("not a guaranteed Pos 1-5 assignment. We will infer positions later")
    print("using lane, roaming, and economy statistics.")


if __name__ == "__main__":
    main()
