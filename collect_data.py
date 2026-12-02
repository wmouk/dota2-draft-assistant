
"""
Collect ranked All Pick Dota 2 matches from OpenDota.

Usage:
    python collect_data.py --target 1000

Game mode 1 = All Pick
Lobby type 7 = Ranked
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://api.opendota.com/api/publicMatches"

# Separate dataset: the old matches.csv remains untouched.
OUTPUT = Path("data/matches_all_pick_ranked.csv")

GAME_MODE_ALL_PICK = 22
LOBBY_TYPE_RANKED = 7


def parse_team(value):
    if value is None:
        return []

    if isinstance(value, list):
        raw = value
    elif isinstance(value, str):
        raw = value.split(",") if value.strip() else []
    else:
        return []

    result = []

    for item in raw:
        try:
            hero_id = int(item)
            if hero_id > 0:
                result.append(hero_id)
        except (TypeError, ValueError):
            continue

    return result


def fetch_page(session, cursor=None, retries=5):
    params = {}

    if cursor is not None:
        params["less_than_match_id"] = cursor

    for attempt in range(retries):
        try:
            response = session.get(
                API_URL,
                params=params,
                timeout=30
            )

            if response.status_code == 429:
                wait = 10 * (attempt + 1)
                print(f"Rate limited. Waiting {wait} seconds...")
                time.sleep(wait)
                continue

            response.raise_for_status()

            payload = response.json()

            if not isinstance(payload, list):
                raise RuntimeError(
                    f"Unexpected API response: {payload}"
                )

            return payload

        except requests.RequestException as exc:
            wait = 5 * (attempt + 1)
            print(f"Request error: {exc}")
            print(f"Retrying in {wait} seconds...")
            time.sleep(wait)

    raise RuntimeError("Maximum number of retries exceeded.")


def save_checkpoint(rows):
    if not rows:
        return

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    new_df = pd.DataFrame(rows)

    if OUTPUT.exists():
        old_df = pd.read_csv(OUTPUT)
        combined = pd.concat(
            [old_df, new_df],
            ignore_index=True
        )
    else:
        combined = new_df

    combined = combined.drop_duplicates(
        subset=["match_id"]
    )

    combined.to_csv(OUTPUT, index=False)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        type=int,
        default=1000,
        help="Number of ranked All Pick matches to collect"
    )

    parser.add_argument(
        "--pause",
        type=float,
        default=1.2,
        help="Seconds between requests"
    )

    args = parser.parse_args()

    if args.target <= 0:
        raise ValueError("--target must be greater than zero")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    session = requests.Session()

    session.headers.update({
        "User-Agent": "Dota2-Draft-Assistant/2.0"
    })

    # Load existing progress so collection can be resumed.
    if OUTPUT.exists():
        existing = pd.read_csv(OUTPUT)

        existing_ids = set(
            existing["match_id"].astype(int)
        )

        rows = existing.to_dict("records")

        print(f"Existing matches: {len(existing_ids)}")
    else:
        existing_ids = set()
        rows = []

    cursor = None
    request_count = 0

    scanned = 0
    rejected_mode = 0
    rejected_lobby = 0
    rejected_draft = 0

    print("\nCollecting ranked All Pick matches...")
    print(f"Target: {args.target}")
    print("Game mode: All Pick (1)")
    print("Lobby type: Ranked (7)\n")

    while len(existing_ids) < args.target:

        page = fetch_page(session, cursor)

        request_count += 1

        if not page:
            print("Empty API response. Stopping.")
            break

        min_id = None
        new_rows = []

        for match in page:
            scanned += 1

            match_id = match.get("match_id")

            if match_id is None:
                continue

            try:
                match_id = int(match_id)
            except (TypeError, ValueError):
                continue

            if match_id in existing_ids:
                continue

            min_id = (
                match_id
                if min_id is None
                else min(min_id, match_id)
            )

            try:
                game_mode = int(match.get("game_mode"))
                lobby_type = int(match.get("lobby_type"))
            except (TypeError, ValueError):
                rejected_mode += 1
                continue

            if game_mode != GAME_MODE_ALL_PICK:
                rejected_mode += 1
                continue

            if lobby_type != LOBBY_TYPE_RANKED:
                rejected_lobby += 1
                continue

            radiant = parse_team(
                match.get("radiant_team")
            )

            dire = parse_team(
                match.get("dire_team")
            )

            radiant_win = match.get("radiant_win")

            if (
                len(radiant) != 5
                or len(set(radiant)) != 5
                or len(dire) != 5
                or len(set(dire)) != 5
                or set(radiant) & set(dire)
                or not isinstance(radiant_win, bool)
            ):
                rejected_draft += 1
                continue

            row = {
                "match_id": match_id,
                "radiant_team": ",".join(
                    map(str, radiant)
                ),
                "dire_team": ",".join(
                    map(str, dire)
                ),
                "radiant_win": int(radiant_win),
                "start_time": match.get("start_time"),
                "game_mode": game_mode,
                "lobby_type": lobby_type,
                "avg_rank_tier": match.get("avg_rank_tier"),
                "avg_mmr": match.get("avg_mmr"),
                "duration": match.get("duration"),
                "match_seq_num": match.get("match_seq_num"),
            }

            new_rows.append(row)
            existing_ids.add(match_id)

            if len(existing_ids) >= args.target:
                break

        rows.extend(new_rows)

        # Save after every page so progress is not lost.
        save_checkpoint(new_rows)

        print(
            f"Request {request_count}: "
            f"{len(existing_ids)}/{args.target} matches collected "
            f"(scanned: {scanned})"
        )

        if len(existing_ids) >= args.target:
            break

        if min_id is None:
            # Use the minimum ID from the page even if no valid
            # All Pick matches were found.
            page_ids = []

            for item in page:
                try:
                    page_ids.append(int(item["match_id"]))
                except (KeyError, TypeError, ValueError):
                    continue

            if not page_ids:
                print("Could not determine pagination cursor.")
                break

            min_id = min(page_ids)

        if cursor is not None and min_id >= cursor:
            print("Pagination cursor did not move. Stopping.")
            break

        cursor = min_id

        time.sleep(args.pause)

    print("\n========== COLLECTION SUMMARY ==========")
    print(f"Requests: {request_count}")
    print(f"Matches scanned: {scanned}")
    print(f"Valid ranked All Pick matches: {len(existing_ids)}")
    print(f"Rejected game modes: {rejected_mode}")
    print(f"Rejected lobby types: {rejected_lobby}")
    print(f"Rejected drafts: {rejected_draft}")
    print(f"Saved to: {OUTPUT}")
    print("=========================================")


if __name__ == "__main__":
    main()
