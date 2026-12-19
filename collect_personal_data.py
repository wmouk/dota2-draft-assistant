import argparse
import csv
import json
import time
from pathlib import Path

import requests

API = "https://api.opendota.com/api"
ACCOUNT_ID = 324095662
DATA_DIR = Path("data")

MATCHES_FILE = DATA_DIR / "personal_matches.csv"
DETAILS_FILE = DATA_DIR / "personal_match_details.jsonl"
PLAYERS_FILE = DATA_DIR / "personal_match_players.csv"
STATUS_FILE = DATA_DIR / "personal_match_status.csv"

MATCH_FIELDS = [
    "match_id", "player_slot", "radiant_win", "duration", "game_mode",
    "lobby_type", "hero_id", "start_time", "version", "kills", "deaths",
    "assists", "average_rank", "leaver_status", "party_size", "hero_variant",
]

PLAYER_FIELDS = [
    "match_id", "account_id", "is_target_player", "player_slot",
    "is_radiant", "hero_id", "radiant_win", "player_win", "lane",
    "lane_role", "is_roaming", "gold_per_min", "xp_per_min", "last_hits",
    "denies", "net_worth", "level", "kills", "deaths", "assists",
    "duration", "start_time", "game_mode", "lobby_type", "average_rank",
]

STATUS_FIELDS = ["match_id", "status", "http_status", "message"]


def get_json(session, url, params=None, retries=5):
    for attempt in range(retries):
        try:
            response = session.get(url, params=params, timeout=40)
            if response.status_code == 429:
                wait = min(60, 5 * (attempt + 1))
                print(f"Rate limited. Waiting {wait}s...")
                time.sleep(wait)
                continue
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            if attempt == retries - 1:
                raise
            wait = min(60, 3 * (attempt + 1))
            print(f"Request error: {exc}. Retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError("Request failed after retries")


def read_csv_rows(path):
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path, row, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def fetch_personal_matches(session):
    print(f"Fetching match history for account {ACCOUNT_ID}...")
    all_matches = {}
    offset = 0
    limit = 1000

    while True:
        batch = get_json(
            session,
            f"{API}/players/{ACCOUNT_ID}/matches",
            params={"limit": limit, "offset": offset},
        )
        if not batch:
            break

        for match in batch:
            all_matches[int(match["match_id"])] = match

        print(
            f"Fetched page: {len(batch)} records | "
            f"unique matches: {len(all_matches)}"
        )

        if len(batch) < limit:
            break

        offset += limit
        time.sleep(1.1)

    matches = sorted(
        all_matches.values(),
        key=lambda item: (item.get("start_time") or 0, item["match_id"]),
    )
    write_csv(MATCHES_FILE, matches, MATCH_FIELDS)
    print(f"Saved {len(matches)} unique matches to {MATCHES_FILE}")
    return matches


def load_status():
    rows = read_csv_rows(STATUS_FILE)
    return {int(row["match_id"]): row for row in rows if row.get("match_id")}


def save_status(status):
    rows = sorted(status.values(), key=lambda row: int(row["match_id"]))
    write_csv(STATUS_FILE, rows, STATUS_FIELDS)


def parse_match_players(match):
    match_id = match.get("match_id")
    radiant_win = match.get("radiant_win")
    duration = match.get("duration")
    start_time = match.get("start_time")
    game_mode = match.get("game_mode")
    lobby_type = match.get("lobby_type")
    average_rank = match.get("average_rank")

    result = []
    for player in match.get("players", []):
        slot = player.get("player_slot")
        is_radiant = slot is not None and int(slot) < 128
        player_win = None
        if radiant_win is not None and slot is not None:
            player_win = bool(radiant_win) == is_radiant

        row = {
            "match_id": match_id,
            "account_id": player.get("account_id"),
            "is_target_player": player.get("account_id") == ACCOUNT_ID,
            "player_slot": slot,
            "is_radiant": is_radiant if slot is not None else None,
            "hero_id": player.get("hero_id"),
            "radiant_win": radiant_win,
            "player_win": player_win,
            "lane": player.get("lane"),
            "lane_role": player.get("lane_role"),
            "is_roaming": player.get("is_roaming"),
            "gold_per_min": player.get("gold_per_min"),
            "xp_per_min": player.get("xp_per_min"),
            "last_hits": player.get("last_hits"),
            "denies": player.get("denies"),
            "net_worth": player.get("net_worth"),
            "level": player.get("level"),
            "kills": player.get("kills"),
            "deaths": player.get("deaths"),
            "assists": player.get("assists"),
            "duration": duration,
            "start_time": start_time,
            "game_mode": game_mode,
            "lobby_type": lobby_type,
            "average_rank": average_rank,
        }
        result.append(row)
    return result


def collect_details(session, matches, details_limit, delay):
    status = load_status()
    parsed_ids = {
        match_id for match_id, row in status.items()
        if row.get("status") == "parsed"
    }

    pending = [
        match for match in matches
        if int(match["match_id"]) not in parsed_ids
    ]
    if details_limit > 0:
        pending = pending[:details_limit]

    print(f"Already parsed: {len(parsed_ids)}")
    print(f"Details to request this run: {len(pending)}")

    if not pending:
        print("No pending matches.")
        return

    with DETAILS_FILE.open("a", encoding="utf-8") as details_file:
        for index, summary in enumerate(pending, start=1):
            match_id = int(summary["match_id"])
            try:
                detail = get_json(session, f"{API}/matches/{match_id}")
                details_file.write(json.dumps(detail, ensure_ascii=False) + "\n")
                details_file.flush()

                player_rows = parse_match_players(detail)
                if len(player_rows) >= 10:
                    for row in player_rows:
                        append_csv(PLAYERS_FILE, row, PLAYER_FIELDS)
                    status[match_id] = {
                        "match_id": match_id,
                        "status": "parsed",
                        "http_status": 200,
                        "message": f"{len(player_rows)} players",
                    }
                else:
                    status[match_id] = {
                        "match_id": match_id,
                        "status": "unparsed",
                        "http_status": 200,
                        "message": f"Only {len(player_rows)} player records",
                    }

            except requests.HTTPError as exc:
                code = exc.response.status_code if exc.response is not None else ""
                status[match_id] = {
                    "match_id": match_id,
                    "status": "failed",
                    "http_status": code,
                    "message": str(exc)[:250],
                }
            except Exception as exc:
                status[match_id] = {
                    "match_id": match_id,
                    "status": "failed",
                    "http_status": "",
                    "message": str(exc)[:250],
                }

            save_status(status)
            if index % 10 == 0 or index == len(pending):
                parsed = sum(row.get("status") == "parsed" for row in status.values())
                unparsed = sum(row.get("status") == "unparsed" for row in status.values())
                failed = sum(row.get("status") == "failed" for row in status.values())
                print(
                    f"{index}/{len(pending)} this run | "
                    f"parsed={parsed}, unparsed={unparsed}, failed={failed}"
                )
            time.sleep(delay)


def main():
    parser = argparse.ArgumentParser(
        description="Collect your OpenDota match history and detailed player data."
    )
    parser.add_argument(
        "--details-limit",
        type=int,
        default=20,
        help="Number of match details to fetch this run; use 0 for all pending matches.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.2,
        help="Seconds between detail requests (default: 1.2).",
    )
    parser.add_argument(
        "--skip-history",
        action="store_true",
        help="Do not refetch match history; use existing personal_matches.csv.",
    )
    args = parser.parse_args()

    if args.details_limit < 0:
        parser.error("--details-limit must be 0 or greater.")
    if args.delay < 1.0:
        parser.error("--delay must be at least 1.0 seconds.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "Dota2-Personal-Hero-Recommender/1.0"})

    if args.skip_history:
        matches = read_csv_rows(MATCHES_FILE)
        if not matches:
            raise SystemExit(f"No match history found at {MATCHES_FILE}")
        matches = [
            {**row, "match_id": int(row["match_id"])}
            for row in matches
        ]
        print(f"Loaded {len(matches)} matches from {MATCHES_FILE}")
    else:
        matches = fetch_personal_matches(session)

    collect_details(session, matches, args.details_limit, args.delay)

    print("\nFinished.")
    print(f"Match history: {MATCHES_FILE}")
    print(f"Full match JSON: {DETAILS_FILE}")
    print(f"Player rows: {PLAYERS_FILE}")
    print(f"Request status: {STATUS_FILE}")


if __name__ == "__main__":
    main()
