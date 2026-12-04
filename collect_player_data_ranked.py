"""
Collect player-level details for Ranked All Pick matches.

Source:
    data/matches_all_pick_ranked.csv

Outputs:
    data/match_players_ranked.csv
    data/match_details_status_ranked.csv

This is a fresh dataset and does not overwrite the earlier match_players.csv.
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://api.opendota.com/api"
MATCHES_FILE = Path("data/matches_all_pick_ranked.csv")
PLAYERS_FILE = Path("data/match_players_ranked.csv")
STATUS_FILE = Path("data/match_details_status_ranked.csv")

PLAYER_COLUMNS = [
    "match_id",
    "account_id",
    "player_slot",
    "is_radiant",
    "hero_id",
    "radiant_win",
    "player_win",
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
        description="Fetch detailed player data for Ranked All Pick matches."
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
    args = parser.parse_args()

    if not MATCHES_FILE.exists():
        raise FileNotFoundError(
            f"{MATCHES_FILE} not found. Make sure the Ranked All Pick dataset exists."
        )

    matches = pd.read_csv(MATCHES_FILE)
    required = {"match_id", "game_mode", "lobby_type"}
    missing = required - set(matches.columns)
    if missing:
        raise ValueError(f"Missing columns in source dataset: {sorted(missing)}")

    matches["match_id"] = pd.to_numeric(matches["match_id"], errors="coerce")
    matches = matches.dropna(subset=["match_id"]).copy()
    matches["match_id"] = matches["match_id"].astype("int64")
    matches = matches[
        (matches["game_mode"] == 22) & (matches["lobby_type"] == 7)
    ].drop_duplicates(subset=["match_id"])

    processed_ids = load_ids(STATUS_FILE, "match_id")
    player_match_ids = load_ids(PLAYERS_FILE, "match_id")
    processed_ids |= player_match_ids

    candidates = matches[~matches["match_id"].isin(processed_ids)].head(args.limit)

    if candidates.empty:
        print("No unprocessed Ranked All Pick matches found.")
        print(f"Player data: {PLAYERS_FILE}")
        return

    session = requests.Session()
    session.headers.update({"User-Agent": "Dota2-Draft-Assistant/1.0"})

    player_rows = []
    status_rows = []
    parsed_count = 0
    unparsed_count = 0
    failed_count = 0

    print(f"Fetching detailed player data for {len(candidates)} Ranked All Pick matches...")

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
            radiant_win = as_bool(payload.get("radiant_win"))

            if not isinstance(players, list) or len(players) != 10 or radiant_win is None:
                status_rows.append({
                    "match_id": match_id,
                    "status": "unparsed",
                    "reason": "Missing radiant_win or OpenDota did not return exactly 10 players",
                })
                unparsed_count += 1
            else:
                current_match_rows = []

                for player in players:
                    player_slot = as_int(player.get("player_slot"))
                    hero_id = as_int(player.get("hero_id"))

                    if player_slot is None or hero_id is None or hero_id <= 0:
                        continue

                    is_radiant = player_slot < 128
                    player_win = is_radiant == radiant_win

                    current_match_rows.append({
                        "match_id": match_id,
                        "account_id": as_int(player.get("account_id")),
                        "player_slot": player_slot,
                        "is_radiant": is_radiant,
                        "hero_id": hero_id,
                        "radiant_win": radiant_win,
                        "player_win": player_win,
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

                if len(current_match_rows) == 10:
                    player_rows.extend(current_match_rows)
                    status_rows.append({
                        "match_id": match_id,
                        "status": "parsed",
                        "reason": "",
                    })
                    parsed_count += 1
                else:
                    status_rows.append({
                        "match_id": match_id,
                        "status": "unparsed",
                        "reason": f"Only {len(current_match_rows)}/10 valid player records",
                    })
                    unparsed_count += 1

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
    print("\nThe new dataset includes account_id, radiant_win, and player_win.")
    print("Some account_id values may be missing if players have hidden their profiles.")


if __name__ == "__main__":
    main()
