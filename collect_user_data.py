
import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests


API = "https://api.opendota.com/api"
REQUEST_DELAY = 2.0
MAX_BATCH_SIZE = 50
MAX_429_RETRIES = 2

MATCH_FIELDS = [
    "match_id", "account_id", "is_target_player",
    "player_slot", "is_radiant", "hero_id",
    "radiant_win", "player_win",
    "lane", "lane_role", "is_roaming",
    "gold_per_min", "xp_per_min",
    "last_hits", "denies", "net_worth",
    "level", "kills", "deaths", "assists",
    "duration", "start_time", "game_mode",
    "lobby_type", "average_rank"
]

HISTORY_FIELDS = [
    "match_id", "player_slot", "radiant_win",
    "duration", "game_mode", "lobby_type",
    "hero_id", "start_time", "version",
    "kills", "deaths", "assists",
    "average_rank", "leaver_status",
    "party_size", "hero_variant"
]

STATUS_FIELDS = [
    "match_id", "status", "error",
    "attempts", "updated_at"
]


class RateLimitPause(Exception):
    pass


def now_string():
    return datetime.now(timezone.utc).isoformat()


def make_session():
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Dota2-Hero-Recommendation-Project/1.0"
    })
    return session


def api_get(session, url, params=None):
    for attempt in range(MAX_429_RETRIES + 1):
        try:
            response = session.get(
                url,
                params=params,
                timeout=45
            )
        except requests.RequestException as exc:
            if attempt < 2:
                wait = 5 * (attempt + 1)
                print(f"Connection error. Waiting {wait}s...")
                time.sleep(wait)
                continue
            raise RuntimeError(str(exc))

        if response.status_code == 429:
            if attempt >= MAX_429_RETRIES:
                raise RateLimitPause(
                    "OpenDota rate limit reached. "
                    "Stop now and continue in a later run."
                )

            retry_after = response.headers.get("Retry-After")

            try:
                wait = int(retry_after)
            except (TypeError, ValueError):
                wait = 30 * (attempt + 1)

            wait = max(5, min(wait, 120))
            print(
                f"Rate limited (429). "
                f"Waiting {wait}s before retry..."
            )
            time.sleep(wait)
            continue

        if response.status_code >= 500:
            if attempt < 2:
                wait = 5 * (attempt + 1)
                print(
                    f"OpenDota server error "
                    f"({response.status_code}). Waiting {wait}s..."
                )
                time.sleep(wait)
                continue

        response.raise_for_status()
        return response.json()

    raise RuntimeError("Request failed after retries.")


def fetch_history(session, account_id, max_matches=0):
    url = f"{API}/players/{account_id}/matches"

    matches = {}
    offset = 0
    page_size = 1000

    print(f"Fetching match history for account {account_id}...")

    while True:
        params = {
            "limit": page_size,
            "offset": offset
        }

        data = api_get(session, url, params)

        if not isinstance(data, list) or not data:
            break

        for match in data:
            match_id = match.get("match_id")
            if match_id is not None:
                matches[str(match_id)] = match

        print(f"History records collected: {len(matches)}")

        offset += len(data)

        if max_matches > 0 and len(matches) >= max_matches:
            break

        if len(data) < page_size:
            break

        time.sleep(REQUEST_DELAY)

    result = list(matches.values())

    if max_matches > 0:
        result = result[:max_matches]

    return result


def save_history(matches, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=HISTORY_FIELDS,
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(matches)

    print(f"Saved {len(matches)} unique matches to {path}")


def load_history(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Match history not found: {path}"
        )

    with path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        return list(csv.DictReader(file))


def load_status(path):
    status = {}

    if not path.exists():
        return status

    with path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        for row in csv.DictReader(file):
            match_id = str(row.get("match_id", "")).strip()

            if not match_id:
                continue

            status[match_id] = {
                "match_id": match_id,
                "status": row.get("status", "pending"),
                "error": row.get("error", ""),
                "attempts": row.get("attempts", "0"),
                "updated_at": row.get("updated_at", "")
            }

    return status


def save_status(status, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = sorted(
        status.values(),
        key=lambda item: int(item["match_id"])
    )

    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=STATUS_FIELDS
        )
        writer.writeheader()
        writer.writerows(rows)


def extract_player_rows(match_data, account_id):
    rows = []

    match_id = match_data.get("match_id")
    radiant_win = match_data.get("radiant_win")

    for player in match_data.get("players", []):
        slot = player.get("player_slot")

        if slot is None:
            continue

        is_radiant = int(slot) < 128

        player_account_id = player.get("account_id")

        is_target = (
            player_account_id is not None
            and str(player_account_id) == str(account_id)
        )

        player_win = None

        if radiant_win is not None:
            player_win = (
                bool(radiant_win) == is_radiant
            )

        row = {
            "match_id": match_id,
            "account_id": player_account_id,
            "is_target_player": is_target,
            "player_slot": slot,
            "is_radiant": is_radiant,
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
            "duration": match_data.get("duration"),
            "start_time": match_data.get("start_time"),
            "game_mode": match_data.get("game_mode"),
            "lobby_type": match_data.get("lobby_type"),
            "average_rank": match_data.get("average_rank")
        }

        rows.append(row)

    return rows


def rebuild_player_csv(details_dir, output_path, account_id):
    all_rows = []

    for json_path in sorted(details_dir.glob("*.json")):
        try:
            with json_path.open("r", encoding="utf-8") as file:
                match_data = json.load(file)

            all_rows.extend(
                extract_player_rows(match_data, account_id)
            )

        except Exception as exc:
            print(
                f"Warning: could not read {json_path.name}: {exc}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=MATCH_FIELDS
        )
        writer.writeheader()
        writer.writerows(all_rows)

    return len(all_rows)


def collect_details(
    session,
    matches,
    account_id,
    details_dir,
    status_path,
    output_path,
    details_limit
):
    details_dir.mkdir(parents=True, exist_ok=True)

    status = load_status(status_path)

    # Ensure every match in the history has a status entry.
    for match in matches:
        match_id = str(match["match_id"])

        if match_id not in status:
            status[match_id] = {
                "match_id": match_id,
                "status": "pending",
                "error": "",
                "attempts": "0",
                "updated_at": now_string()
            }

    pending = []

    for match in matches:
        match_id = str(match["match_id"])
        json_path = details_dir / f"{match_id}.json"

        if (
            status[match_id]["status"] == "parsed"
            and json_path.exists()
        ):
            continue

        pending.append(match_id)

    # Zero also means one normal batch, not unlimited processing.
    batch_size = details_limit if details_limit > 0 else MAX_BATCH_SIZE
    batch_size = min(batch_size, MAX_BATCH_SIZE)

    selected = pending[:batch_size]

    print(f"Already parsed: {len(matches) - len(pending)}")
    print(f"Pending matches: {len(pending)}")
    print(f"Details to request this run: {len(selected)}")
    print(f"Batch size: {batch_size}")

    parsed_this_run = 0
    failed_this_run = 0
    rate_limited = False

    try:
        for index, match_id in enumerate(selected, start=1):
            url = f"{API}/matches/{match_id}"

            try:
                data = api_get(session, url)

                if not isinstance(data, dict) or not data.get("players"):
                    raise RuntimeError(
                        "Match response contains no player data."
                    )

                json_path = details_dir / f"{match_id}.json"
                temp_path = json_path.with_suffix(".tmp")

                with temp_path.open("w", encoding="utf-8") as file:
                    json.dump(data, file, ensure_ascii=False)

                temp_path.replace(json_path)

                status[match_id].update({
                    "status": "parsed",
                    "error": "",
                    "attempts": str(
                        int(status[match_id].get("attempts") or 0) + 1
                    ),
                    "updated_at": now_string()
                })

                parsed_this_run += 1

            except RateLimitPause as exc:
                status[match_id].update({
                    "status": "pending",
                    "error": str(exc),
                    "updated_at": now_string()
                })

                rate_limited = True
                print("\nRate limit reached. Stopping this batch.")
                break

            except Exception as exc:
                status[match_id].update({
                    "status": "failed",
                    "error": str(exc),
                    "attempts": str(
                        int(status[match_id].get("attempts") or 0) + 1
                    ),
                    "updated_at": now_string()
                })

                failed_this_run += 1
                print(f"Failed match {match_id}: {exc}")

            # Save progress after every match.
            save_status(status, status_path)

            if index % 10 == 0 or index == len(selected):
                print(
                    f"Processed {index}/{len(selected)} this run | "
                    f"parsed={parsed_this_run}, "
                    f"failed={failed_this_run}"
                )

            time.sleep(REQUEST_DELAY)

    except KeyboardInterrupt:
        print("\nStopped by user. Saving progress...")

    finally:
        save_status(status, status_path)

        row_count = rebuild_player_csv(
            details_dir,
            output_path,
            account_id
        )

        print(f"\nPlayer rows saved: {row_count}")

    remaining = sum(
        1 for match in matches
        if status[str(match["match_id"])]["status"] != "parsed"
    )

    print("\nCollection batch finished.")
    print(f"Parsed this run: {parsed_this_run}")
    print(f"Failed this run: {failed_this_run}")
    print(f"Remaining matches: {remaining}")

    if rate_limited:
        print(
            "OpenDota rate limit reached. "
            "Wait before starting the next batch."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Collect Dota 2 data for any player."
    )

    parser.add_argument(
        "--account-id",
        type=int,
        required=True
    )

    parser.add_argument(
        "--max-matches",
        type=int,
        default=0
    )

    parser.add_argument(
        "--details-limit",
        type=int,
        default=50
    )

    parser.add_argument(
        "--skip-history",
        action="store_true"
    )

    args = parser.parse_args()

    if args.account_id <= 0:
        parser.error("Account ID must be positive.")

    if args.max_matches < 0 or args.details_limit < 0:
        parser.error("Limits cannot be negative.")

    user_dir = (
        Path("data") / "users" / str(args.account_id)
    )

    history_path = user_dir / "matches.csv"
    details_dir = user_dir / "match_details"
    players_path = user_dir / "match_players.csv"
    status_path = user_dir / "match_status.csv"

    user_dir.mkdir(parents=True, exist_ok=True)

    session = make_session()

    if args.skip_history:
        matches = load_history(history_path)
        print(f"Using existing history: {len(matches)} matches")
    else:
        matches = fetch_history(
            session,
            args.account_id,
            args.max_matches
        )
        save_history(matches, history_path)

    collect_details(
        session=session,
        matches=matches,
        account_id=args.account_id,
        details_dir=details_dir,
        status_path=status_path,
        output_path=players_path,
        details_limit=args.details_limit
    )

    print("\nUser data directory:", user_dir)
    print("Match history:", history_path)
    print("Player data:", players_path)
    print("Status file:", status_path)


if __name__ == "__main__":
    main()
