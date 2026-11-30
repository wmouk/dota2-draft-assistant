"""
Collect public Dota 2 match drafts from OpenDota.

Usage:
    python collect_data.py --target 5000

OpenDota's /publicMatches endpoint returns up to 100 matches per request.
The script pauses between requests to avoid sending requests too quickly.
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://api.opendota.com/api/publicMatches"
OUTPUT = Path("data/matches.csv")


def parse_team(value):
    """OpenDota may represent a team as a comma-separated string or a list."""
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


def fetch_page(session, less_than_match_id=None):
    params = {}
    if less_than_match_id is not None:
        params["less_than_match_id"] = less_than_match_id

    response = session.get(API_URL, params=params, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise RuntimeError(f"Unexpected OpenDota response: {payload}")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=5000,
                        help="Number of valid matches to collect (default: 5000)")
    parser.add_argument("--pause", type=float, default=1.1,
                        help="Seconds between API requests (default: 1.1)")
    args = parser.parse_args()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "Dota2-Draft-Assistant/1.0"})

    rows = []
    cursor = None
    seen = set()
    request_count = 0

    print(f"Collecting up to {args.target} valid matches from OpenDota...")

    while len(rows) < args.target:
        try:
            page = fetch_page(session, cursor)
        except requests.RequestException as exc:
            print(f"Request failed: {exc}. Retrying in 10 seconds...")
            time.sleep(10)
            continue

        request_count += 1
        if not page:
            print("OpenDota returned an empty page. Stopping.")
            break

        min_id_in_page = None

        for match in page:
            match_id = match.get("match_id")
            if match_id is None:
                continue

            try:
                match_id = int(match_id)
            except (TypeError, ValueError):
                continue

            min_id_in_page = match_id if min_id_in_page is None else min(min_id_in_page, match_id)

            if match_id in seen:
                continue
            seen.add(match_id)

            radiant = parse_team(match.get("radiant_team"))
            dire = parse_team(match.get("dire_team"))
            radiant_win = match.get("radiant_win")

            # A complete draft must contain exactly five distinct heroes per side.
            if len(radiant) != 5 or len(set(radiant)) != 5:
                continue
            if len(dire) != 5 or len(set(dire)) != 5:
                continue
            if set(radiant) & set(dire):
                continue
            if not isinstance(radiant_win, bool):
                continue

            rows.append({
                "match_id": match_id,
                "radiant_team": ",".join(map(str, radiant)),
                "dire_team": ",".join(map(str, dire)),
                "radiant_win": int(radiant_win),
                "start_time": match.get("start_time"),
            })

            if len(rows) >= args.target:
                break

        print(f"Request {request_count}: collected {len(rows)}/{args.target} valid matches")

        if min_id_in_page is None:
            print("Could not find a match ID to continue pagination.")
            break

        cursor = min_id_in_page
        time.sleep(args.pause)

    if not rows:
        raise RuntimeError(
            "No valid matches collected. Check OpenDota availability and API response."
        )

    new_df = pd.DataFrame(rows).drop_duplicates(subset=["match_id"])

    if OUTPUT.exists():
        old_df = pd.read_csv(OUTPUT)
        combined = pd.concat([old_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["match_id"])
    else:
        combined = new_df

    combined.to_csv(OUTPUT, index=False)
    print(f"\nSaved {len(combined)} unique matches to {OUTPUT}")
    print("Next step: python train_model.py")


if __name__ == "__main__":
    main()
