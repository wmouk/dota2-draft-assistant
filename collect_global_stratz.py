
import argparse
import csv
import json
import os
import time
from pathlib import Path

import requests


BASE_DIR = Path("data/global_stratz")

STRATZ_API_URL = "https://api.stratz.com/graphql"
OPENDOTA_BASE_URL = "https://api.opendota.com/api"
OPENDOTA_PLAYERS_URL = f"{OPENDOTA_BASE_URL}/proPlayers"

ALL_PICK_GAME_MODE = 22

ALLOWED_MODES = {"ALL_PICK", "ALL_PICK_RANKED"}

VALID_POSITIONS = {
    "POSITION_1",
    "POSITION_2",
    "POSITION_3",
    "POSITION_4",
    "POSITION_5",
}


MATCH_QUERY = """
query($id: Long!) {
    match(id: $id) {
        id
        didRadiantWin
        gameMode
        lobbyType
        analysisOutcome
        durationSeconds
        startDateTime
        players {
            steamAccountId
            playerSlot
            isRadiant
            isVictory
            heroId
            position
            lane
            role
            roleBasic
            kills
            deaths
            assists
            goldPerMinute
            experiencePerMinute
            numLastHits
            networth
        }
    }
}
"""


MATCH_COLUMNS = [
    "match_id",
    "game_mode",
    "lobby_type",
    "analysis_outcome",
    "duration_seconds",
    "start_date_time",
    "players_count",
    "positioned_players",
]

PLAYER_COLUMNS = [
    "match_id",
    "account_id",
    "player_slot",
    "is_radiant",
    "is_victory",
    "hero_id",
    "position",
    "lane",
    "role",
    "role_basic",
    "kills",
    "deaths",
    "assists",
    "gold_per_minute",
    "experience_per_minute",
    "num_last_hits",
    "networth",
]

JOURNAL_COLUMNS = ["match_id", "status"]


def ensure_files():
    BASE_DIR.mkdir(parents=True, exist_ok=True)

    files = [
        ("full_matches.csv", MATCH_COLUMNS),
        ("match_players.csv", PLAYER_COLUMNS),
        ("completed_matches.csv", JOURNAL_COLUMNS),

        # New files for OpenDota All Pick filtering.
        ("all_pick_candidate_matches.csv", ["match_id"]),
        ("opendota_processed_accounts.csv", [
            "account_id",
            "history_count",
        ]),

        # Old files are preserved for compatibility.
        ("candidate_matches.csv", ["match_id"]),
        ("processed_accounts.csv", [
            "account_id",
            "history_count",
        ]),
        ("seed_players.csv", [
            "account_id",
            "name",
            "team_name",
            "last_match_time",
        ]),
    ]

    for filename, columns in files:
        path = BASE_DIR / filename

        if not path.exists():
            with path.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as f:
                csv.DictWriter(
                    f,
                    fieldnames=columns,
                ).writeheader()

    (BASE_DIR / "errors.jsonl").touch(exist_ok=True)


def read_ids(filename, column):
    path = BASE_DIR / filename

    if not path.exists():
        return set()

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as f:
        return {
            str(row[column])
            for row in csv.DictReader(f)
            if row.get(column)
        }


def append_csv(filename, columns, row):
    path = BASE_DIR / filename

    with path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=columns,
        )
        writer.writerow(row)


def log_error(match_id, error):
    path = BASE_DIR / "errors.jsonl"

    with path.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "match_id": str(match_id),
                    "error": str(error),
                },
                ensure_ascii=False,
            ) + "\n"
        )


def get_stratz_session():
    token = os.environ.get("STRATZ_TOKEN")

    if not token:
        raise RuntimeError(
            "STRATZ_TOKEN is not set in this CMD window."
        )

    session = requests.Session()

    session.headers.update({
        "Authorization": "Bearer " + token,
        "Content-Type": "application/json",
        "GraphQL-Require-Preflight": "true",
    })

    return session


def get_opendota_session():
    return requests.Session()


def graphql(session, query, variables):
    while True:
        try:
            response = session.post(
                STRATZ_API_URL,
                json={
                    "query": query,
                    "variables": variables,
                },
                timeout=45,
            )

            if response.status_code == 429:
                wait = int(
                    response.headers.get("Retry-After", 120)
                )

                print(
                    f"STRATZ RATE LIMIT. Waiting {wait} seconds..."
                )

                time.sleep(wait + 2)
                continue

            if response.status_code >= 500:
                print(
                    "STRATZ SERVER ERROR:",
                    response.status_code,
                )

                time.sleep(60)
                continue

            response.raise_for_status()

            result = response.json()

            if result.get("errors"):
                raise RuntimeError(
                    json.dumps(
                        result["errors"],
                        ensure_ascii=False,
                    )
                )

            return result.get("data", {})

        except requests.RequestException as exc:
            print("STRATZ NETWORK ERROR:", exc)
            time.sleep(30)


def opendota_get_matches(session, account_id, limit):
    """
    Return only All Pick matches from an OpenDota player history.

    No lobby_type filter is used:
    both Ranked and Unranked All Pick are retained.
    """

    url = (
        f"{OPENDOTA_BASE_URL}/players/"
        f"{account_id}/matches"
    )

    all_matches = []
    offset = 0

    while offset < limit:
        page_size = min(100, limit - offset)

        while True:
            try:
                response = session.get(
                    url,
                    params={
                        "limit": page_size,
                        "offset": offset,
                        "game_mode": ALL_PICK_GAME_MODE,
                    },
                    timeout=45,
                )

                if response.status_code == 429:
                    wait = int(
                        response.headers.get("Retry-After", 60)
                    )

                    print(
                        "OPENDOTA RATE LIMIT. "
                        f"Waiting {wait} seconds..."
                    )

                    time.sleep(wait + 2)
                    continue

                if response.status_code >= 500:
                    print(
                        "OPENDOTA SERVER ERROR:",
                        response.status_code,
                    )

                    time.sleep(30)
                    continue

                response.raise_for_status()

                matches = response.json()

                if not isinstance(matches, list):
                    raise RuntimeError(
                        "Unexpected OpenDota response."
                    )

                all_matches.extend(matches)
                break

            except requests.RequestException as exc:
                print("OPENDOTA NETWORK ERROR:", exc)
                time.sleep(20)

        if len(matches) < page_size:
            break

        offset += page_size

    return all_matches


def download_seed_players():
    path = BASE_DIR / "seed_players.csv"

    if path.exists() and path.stat().st_size > 100:
        with path.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as f:
            players = list(csv.DictReader(f))

        print(
            "Loaded cached seed accounts:",
            len(players),
        )

        return players

    print("Downloading OpenDota account list...")

    response = requests.get(
        OPENDOTA_PLAYERS_URL,
        timeout=45,
    )

    response.raise_for_status()

    data = response.json()

    players = [
        p for p in data
        if p.get("account_id")
        and p.get("last_match_time")
    ]

    players.sort(
        key=lambda p: p.get("last_match_time", 0),
        reverse=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "account_id",
                "name",
                "team_name",
                "last_match_time",
            ],
        )

        writer.writeheader()

        for p in players:
            writer.writerow({
                "account_id": p["account_id"],
                "name": p.get("name", ""),
                "team_name": p.get("team_name", ""),
                "last_match_time": p.get(
                    "last_match_time",
                    "",
                ),
            })

    print("Seed accounts saved:", len(players))

    return players


def collect_account_histories(
    opendota_session,
    players,
    player_limit,
    matches_per_player,
):
    processed = read_ids(
        "opendota_processed_accounts.csv",
        "account_id",
    )

    candidates = read_ids(
        "all_pick_candidate_matches.csv",
        "match_id",
    )

    selected = players[:player_limit]

    print("\nOPENDOTA ALL PICK HISTORY COLLECTION")
    print("Accounts selected:", len(selected))
    print("Already processed:", len(processed))
    print("Existing All Pick candidates:", len(candidates))

    for index, player in enumerate(selected, 1):
        account_id = str(player["account_id"])

        if account_id in processed:
            continue

        print(
            f"\n[{index}/{len(selected)}] "
            f"{player.get('name', '')} | {account_id}"
        )

        matches = opendota_get_matches(
            opendota_session,
            account_id,
            matches_per_player,
        )

        collected = 0
        added = 0

        for match in matches:
            if match.get("game_mode") != ALL_PICK_GAME_MODE:
                continue

            match_id = str(match.get("match_id", ""))

            if not match_id:
                continue

            collected += 1

            if match_id not in candidates:
                append_csv(
                    "all_pick_candidate_matches.csv",
                    ["match_id"],
                    {"match_id": match_id},
                )

                candidates.add(match_id)
                added += 1

        append_csv(
            "opendota_processed_accounts.csv",
            ["account_id", "history_count"],
            {
                "account_id": account_id,
                "history_count": collected,
            },
        )

        processed.add(account_id)

        print("All Pick matches:", collected)
        print("New unique candidates:", added)
        print("Total unique candidates:", len(candidates))

    return candidates


def save_match(match):
    players = match.get("players") or []
    match_id = str(match["id"])

    positioned = sum(
        1
        for p in players
        if p.get("position") in VALID_POSITIONS
    )

    append_csv(
        "full_matches.csv",
        MATCH_COLUMNS,
        {
            "match_id": match_id,
            "game_mode": match.get("gameMode"),
            "lobby_type": match.get("lobbyType"),
            "analysis_outcome": match.get("analysisOutcome"),
            "duration_seconds": match.get("durationSeconds"),
            "start_date_time": match.get("startDateTime"),
            "players_count": len(players),
            "positioned_players": positioned,
        },
    )

    for p in players:
        append_csv(
            "match_players.csv",
            PLAYER_COLUMNS,
            {
                "match_id": match_id,
                "account_id": p.get("steamAccountId"),
                "player_slot": p.get("playerSlot"),
                "is_radiant": p.get("isRadiant"),
                "is_victory": p.get("isVictory"),
                "hero_id": p.get("heroId"),
                "position": p.get("position"),
                "lane": p.get("lane"),
                "role": p.get("role"),
                "role_basic": p.get("roleBasic"),
                "kills": p.get("kills"),
                "deaths": p.get("deaths"),
                "assists": p.get("assists"),
                "gold_per_minute": p.get("goldPerMinute"),
                "experience_per_minute": p.get(
                    "experiencePerMinute"
                ),
                "num_last_hits": p.get("numLastHits"),
                "networth": p.get("networth"),
            },
        )


def collect_matches(session, candidates, max_new, delay):
    completed = read_ids(
        "completed_matches.csv",
        "match_id",
    )

    pending = sorted(
        candidates - completed,
        key=lambda x: int(x),
        reverse=True,
    )

    if max_new:
        pending = pending[:max_new]

    print("\nSTRATZ FULL MATCH COLLECTION")
    print("Already completed:", len(completed))
    print("All Pick candidates:", len(candidates))
    print("Pending All Pick matches:", len(candidates - completed))
    print("This run:", len(pending))

    stats = {
        "FULL": 0,
        "NO_POSITIONS": 0,
        "REJECTED_MODE": 0,
        "PARTIAL": 0,
        "ERROR": 0,
    }

    for index, match_id in enumerate(pending, 1):
        try:
            data = graphql(
                session,
                MATCH_QUERY,
                {"id": int(match_id)},
            )

            match = data.get("match")

            if not match:
                raise RuntimeError("Match not found")

            players = match.get("players") or []
            game_mode = match.get("gameMode")

            if game_mode not in ALLOWED_MODES:
                status = "REJECTED_MODE"

            elif len(players) != 10:
                status = "PARTIAL"

            elif any(
                p.get("position") not in VALID_POSITIONS
                for p in players
            ):
                status = "NO_POSITIONS"

            else:
                save_match(match)
                status = "FULL"

            append_csv(
                "completed_matches.csv",
                JOURNAL_COLUMNS,
                {
                    "match_id": match_id,
                    "status": status,
                },
            )

            completed.add(match_id)
            stats[status] += 1

            print(
                f"[{index}/{len(pending)}] "
                f"{match_id} | {game_mode} | "
                f"players={len(players)} | {status}"
            )

        except Exception as exc:
            stats["ERROR"] += 1
            log_error(match_id, exc)

            print(
                f"[{index}/{len(pending)}] "
                f"{match_id} | ERROR: {exc}"
            )

        time.sleep(delay)

    print("\nRUN RESULTS")

    for status, count in stats.items():
        print(f"{status}: {count}")

    print("TOTAL UNIQUE COMPLETED:", len(completed))


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Collect All Pick match data using "
            "OpenDota filtering and STRATZ details."
        )
    )

    parser.add_argument(
        "--players",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--matches-per-player",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--max-new-matches",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
    )

    args = parser.parse_args()

    if args.players < 1:
        parser.error("--players must be at least 1")

    if args.matches_per_player < 1:
        parser.error("--matches-per-player must be at least 1")

    if args.max_new_matches < 0:
        parser.error("--max-new-matches cannot be negative")

    ensure_files()

    stratz_session = get_stratz_session()
    opendota_session = get_opendota_session()

    players = download_seed_players()

    collect_account_histories(
        opendota_session,
        players,
        args.players,
        args.matches_per_player,
    )

    candidates = read_ids(
        "all_pick_candidate_matches.csv",
        "match_id",
    )

    collect_matches(
        stratz_session,
        candidates,
        args.max_new_matches,
        args.delay,
    )


if __name__ == "__main__":
    main()
