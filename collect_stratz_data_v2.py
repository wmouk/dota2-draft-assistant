
import argparse
import csv
import json
import os
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests


API_URL = "https://api.stratz.com/graphql"

PAGE_SIZE = 100

POSITIONS = {
    "POSITION_1",
    "POSITION_2",
    "POSITION_3",
    "POSITION_4",
    "POSITION_5",
}

ALLOWED_GAME_MODES = {
    "ALL_PICK",
    "ALL_PICK_RANKED",
}

ALLOWED_LOBBY_TYPES = {
    "RANKED",
    "UNRANKED",
}

PLAYER_FIELDS = [
    "match_id",
    "account_id",
    "is_target_player",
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
    "last_hits",
    "networth",
]

MATCH_FIELDS = [
    "match_id",
    "game_mode",
    "lobby_type",
    "analysis_outcome",
    "duration_seconds",
    "start_date_time",
    "players_count",
    "positioned_players",
    "target_position",
    "target_hero_id",
    "target_win",
]


HISTORY_QUERY = """
query($id: Long!, $take: Int!, $skip: Int!) {
    player(steamAccountId: $id) {
        steamAccountId
        matchCount
        matches(request: {
            take: $take,
            skip: $skip
        }) {
            id
        }
    }
}
"""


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


def make_session():
    token = os.environ.get("STRATZ_TOKEN", "").strip()

    if not token:
        raise SystemExit(
            "ERROR: STRATZ_TOKEN is missing. "
            "Set it with: set STRATZ_TOKEN=your_token"
        )

    session = requests.Session()

    session.headers.update({
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "GraphQL-Require-Preflight": "true",
    })

    return session


def get_retry_after(response):
    """
    Read Retry-After from STRATZ response.
    Supports both seconds and HTTP-date formats.
    """

    value = response.headers.get("Retry-After")

    if not value:
        return None

    try:
        return max(1, float(value))
    except ValueError:
        pass

    try:
        retry_date = parsedate_to_datetime(value)

        if retry_date.tzinfo is None:
            retry_date = retry_date.replace(tzinfo=timezone.utc)

        seconds = (
            retry_date - datetime.now(timezone.utc)
        ).total_seconds()

        return max(1, seconds)

    except Exception:
        return None


def graphql(session, query, variables, max_retries=8):
    """
    Execute a GraphQL request.

    HTTP 429:
        Wait and retry indefinitely.
        This prevents temporary rate limits from losing matches.

    HTTP 5xx:
        Retry with exponential backoff.

    Other HTTP errors and GraphQL errors:
        Raise immediately.
    """

    rate_limit_attempt = 0
    server_attempt = 0
    network_attempt = 0

    while True:
        try:
            response = session.post(
                API_URL,
                json={
                    "query": query,
                    "variables": variables,
                },
                timeout=60,
            )

        except requests.RequestException as error:
            network_attempt += 1

            if network_attempt >= max_retries:
                raise RuntimeError(
                    f"Network error after {network_attempt} attempts: "
                    f"{error}"
                ) from error

            wait = min(15 * (2 ** (network_attempt - 1)), 300)

            print(
                f"Network error: {error}; "
                f"retry in {wait}s "
                f"({network_attempt}/{max_retries})"
            )

            time.sleep(wait)
            continue

        status = response.status_code

        # -----------------------------------------
        # HTTP 429: RATE LIMIT
        # -----------------------------------------

        if status == 429:
            rate_limit_attempt += 1

            retry_after = get_retry_after(response)

            if retry_after is not None:
                wait = retry_after
            else:
                # 60, 120, 240, 480, 900, 900...
                wait = min(
                    60 * (2 ** (rate_limit_attempt - 1)),
                    900,
                )

            print()
            print(
                f"STRATZ RATE LIMIT (HTTP 429). "
                f"Attempt: {rate_limit_attempt}"
            )
            print(f"Waiting {wait:.0f} seconds before retry...")
            print("The current match will NOT be skipped.")
            print()

            time.sleep(wait)
            continue

        # -----------------------------------------
        # HTTP 5xx: SERVER ERROR
        # -----------------------------------------

        if status >= 500:
            server_attempt += 1

            error_text = response.text[:1500]

            if server_attempt >= max_retries:
                raise RuntimeError(
                    f"STRATZ HTTP {status} after "
                    f"{server_attempt} attempts: {error_text}"
                )

            wait = min(
                15 * (2 ** (server_attempt - 1)),
                300,
            )

            print(
                f"STRATZ HTTP {status}; "
                f"retry in {wait}s "
                f"({server_attempt}/{max_retries})"
            )

            time.sleep(wait)
            continue

        # -----------------------------------------
        # OTHER HTTP ERRORS
        # -----------------------------------------

        if status >= 400:
            raise RuntimeError(
                f"STRATZ HTTP {status}: "
                f"{response.text[:2000]}"
            )

        # -----------------------------------------
        # GRAPHQL RESPONSE
        # -----------------------------------------

        try:
            payload = response.json()
        except ValueError as error:
            raise RuntimeError(
                f"Invalid JSON response: {response.text[:1500]}"
            ) from error

        if payload.get("errors"):
            raise RuntimeError(
                "GraphQL error: "
                + json.dumps(
                    payload["errors"],
                    ensure_ascii=False,
                )
            )

        if "data" not in payload:
            raise RuntimeError(
                "GraphQL response has no data: "
                + json.dumps(payload, ensure_ascii=False)[:1500]
            )

        return payload["data"]


def get_match_history(session, account_id, limit, delay):
    """
    Retrieve match IDs in pages of maximum 100.
    """

    match_ids = []
    seen_ids = set()

    offset = 0
    total_matches = None

    print(f"Downloading match history (limit={limit})...")

    while len(match_ids) < limit:
        take = min(PAGE_SIZE, limit - len(match_ids))

        data = graphql(
            session,
            HISTORY_QUERY,
            {
                "id": account_id,
                "take": take,
                "skip": offset,
            },
        )

        player_data = data.get("player")

        if not player_data:
            if offset == 0:
                raise SystemExit(
                    "STRATZ did not return this player. "
                    "Check the Steam account ID."
                )

            break

        if total_matches is None:
            total_matches = player_data.get("matchCount")
            print("Total matches on STRATZ:", total_matches)

        page = player_data.get("matches") or []

        if not page:
            print("No more matches returned.")
            break

        new_ids = 0

        for match in page:
            match_id = match.get("id")

            if match_id is None:
                continue

            match_id = str(match_id)

            if match_id not in seen_ids:
                seen_ids.add(match_id)
                match_ids.append(match_id)
                new_ids += 1

                if len(match_ids) >= limit:
                    break

        print(
            f"History: {len(match_ids)}/{limit} IDs | "
            f"page skip={offset} | received={len(page)}"
        )

        if new_ids == 0:
            print("No new match IDs received; stopping pagination.")
            break

        if len(page) < take:
            break

        offset += take

        if delay > 0:
            time.sleep(delay)

    print("Unique match IDs collected:", len(match_ids))

    return match_ids, total_matches


def write_jsonl(path, item):
    with path.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(item, ensure_ascii=False) + "\n"
        )


def append_csv(path, fields, rows):
    rows = list(rows)

    if not rows:
        return

    exists = path.exists() and path.stat().st_size > 0

    with path.open(
        "a",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore",
        )

        if not exists:
            writer.writeheader()

        writer.writerows(rows)


def mark_completed(path, match_id, status):
    with path.open("a", encoding="utf-8") as file:
        file.write(f"{match_id},{status}\n")


def read_completed_status(path):
    result = {}

    if not path.exists():
        return result

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split(",", 1)

            if len(parts) == 2:
                result[parts[0]] = parts[1]

    return result


def player_to_row(match_id, player, target_id):
    account_id = player.get("steamAccountId")

    return {
        "match_id": match_id,
        "account_id": account_id,
        "is_target_player": (
            str(account_id) == str(target_id)
        ),
        "player_slot": player.get("playerSlot"),
        "is_radiant": player.get("isRadiant"),
        "is_victory": player.get("isVictory"),
        "hero_id": player.get("heroId"),
        "position": player.get("position"),
        "lane": player.get("lane"),
        "role": player.get("role"),
        "role_basic": player.get("roleBasic"),
        "kills": player.get("kills"),
        "deaths": player.get("deaths"),
        "assists": player.get("assists"),
        "gold_per_minute": player.get("goldPerMinute"),
        "experience_per_minute": player.get(
            "experiencePerMinute"
        ),
        "last_hits": player.get("numLastHits"),
        "networth": player.get("networth"),
    }


def match_to_row(match, target_player):
    players = match.get("players") or []

    return {
        "match_id": match.get("id"),
        "game_mode": match.get("gameMode"),
        "lobby_type": match.get("lobbyType"),
        "analysis_outcome": match.get("analysisOutcome"),
        "duration_seconds": match.get("durationSeconds"),
        "start_date_time": match.get("startDateTime"),
        "players_count": len(players),
        "positioned_players": sum(
            1
            for player in players
            if player.get("position") in POSITIONS
        ),
        "target_position": target_player.get("position"),
        "target_hero_id": target_player.get("heroId"),
        "target_win": target_player.get("isVictory"),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Collect position-aware STRATZ match data."
    )

    parser.add_argument(
        "--account-id",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=3813,
        help="Total number of recent matches to request.",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Delay between API requests in seconds.",
    )

    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Retry matches previously recorded as API errors.",
    )

    args = parser.parse_args()

    if args.limit <= 0:
        raise SystemExit("ERROR: --limit must be greater than zero.")

    if args.delay < 0:
        raise SystemExit("ERROR: --delay cannot be negative.")

    account_id = args.account_id

    output_dir = (
        Path("data")
        / "users"
        / str(account_id)
        / "stratz_v2"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    session = make_session()

    full_players_path = output_dir / "match_players.csv"
    target_path = output_dir / "target_player.csv"
    full_matches_path = output_dir / "full_matches.csv"
    no_position_path = output_dir / "matches_without_positions.csv"
    rejected_path = output_dir / "rejected_matches.csv"
    completed_path = output_dir / "completed_matches.csv"
    errors_path = output_dir / "errors.jsonl"

    print("Account ID:", account_id)
    print("Output:", output_dir)
    print("Delay between requests:", args.delay, "seconds")
    print()

    # -----------------------------------------
    # STEP 1: DOWNLOAD MATCH HISTORY
    # -----------------------------------------

    match_ids, total_matches = get_match_history(
        session,
        account_id,
        args.limit,
        args.delay,
    )

    if not match_ids:
        raise SystemExit("No match IDs returned.")

    # -----------------------------------------
    # STEP 2: DETERMINE PENDING MATCHES
    # -----------------------------------------

    completed = read_completed_status(completed_path)

    if args.retry_errors:
        completed = {
            match_id: status
            for match_id, status in completed.items()
            if status != "ERROR"
        }

    pending = [
        match_id
        for match_id in match_ids
        if match_id not in completed
    ]

    print()
    print("Already processed:", len(match_ids) - len(pending))
    print("Remaining:", len(pending))
    print()

    counts = {
        "FULL": 0,
        "NO_POSITIONS": 0,
        "REJECTED_MODE": 0,
        "PARTIAL": 0,
        "TARGET_MISSING": 0,
        "ERROR": 0,
    }

    # -----------------------------------------
    # STEP 3: DOWNLOAD AND CLASSIFY MATCHES
    # -----------------------------------------

    try:
        for index, match_id in enumerate(pending, start=1):

            try:
                data = graphql(
                    session,
                    MATCH_QUERY,
                    {"id": int(match_id)},
                )

                match = data.get("match")

                if not match:
                    raise RuntimeError(
                        "STRATZ returned a null match"
                    )

                players = match.get("players") or []

                game_mode = match.get("gameMode")
                lobby_type = match.get("lobbyType")

                target_players = [
                    player
                    for player in players
                    if str(player.get("steamAccountId"))
                    == str(account_id)
                ]

                if not target_players:
                    status = "TARGET_MISSING"
                    counts[status] += 1

                    row = {
                        "match_id": match_id,
                        "game_mode": game_mode,
                        "lobby_type": lobby_type,
                        "analysis_outcome": match.get(
                            "analysisOutcome"
                        ),
                        "duration_seconds": match.get(
                            "durationSeconds"
                        ),
                        "start_date_time": match.get(
                            "startDateTime"
                        ),
                        "players_count": len(players),
                        "positioned_players": sum(
                            1
                            for player in players
                            if player.get("position") in POSITIONS
                        ),
                        "target_position": None,
                        "target_hero_id": None,
                        "target_win": None,
                    }

                    append_csv(
                        rejected_path,
                        MATCH_FIELDS + ["reason"],
                        [{
                            **row,
                            "reason": (
                                "Target account not found in match"
                            ),
                        }],
                    )

                else:
                    target = target_players[0]

                    if (
                        game_mode not in ALLOWED_GAME_MODES
                        or lobby_type not in ALLOWED_LOBBY_TYPES
                    ):
                        status = "REJECTED_MODE"
                        counts[status] += 1

                        reason = (
                            f"Unsupported game mode/lobby: "
                            f"{game_mode}/{lobby_type}"
                        )

                        append_csv(
                            rejected_path,
                            MATCH_FIELDS + ["reason"],
                            [{
                                **match_to_row(match, target),
                                "reason": reason,
                            }],
                        )

                    elif len(players) != 10:
                        status = "PARTIAL"
                        counts[status] += 1

                        append_csv(
                            rejected_path,
                            MATCH_FIELDS + ["reason"],
                            [{
                                **match_to_row(match, target),
                                "reason": (
                                    f"Expected 10 players, "
                                    f"got {len(players)}"
                                ),
                            }],
                        )

                    elif any(
                        not player.get("heroId")
                        for player in players
                    ):
                        status = "PARTIAL"
                        counts[status] += 1

                        append_csv(
                            rejected_path,
                            MATCH_FIELDS + ["reason"],
                            [{
                                **match_to_row(match, target),
                                "reason": (
                                    "At least one player has no heroId"
                                ),
                            }],
                        )

                    elif any(
                        player.get("position") not in POSITIONS
                        for player in players
                    ):
                        status = "NO_POSITIONS"
                        counts[status] += 1

                        append_csv(
                            no_position_path,
                            MATCH_FIELDS,
                            [match_to_row(match, target)],
                        )

                    else:
                        status = "FULL"
                        counts[status] += 1

                        player_rows = [
                            player_to_row(
                                match_id,
                                player,
                                account_id,
                            )
                            for player in players
                        ]

                        target_rows = [
                            row
                            for row in player_rows
                            if row["is_target_player"]
                        ]

                        append_csv(
                            full_players_path,
                            PLAYER_FIELDS,
                            player_rows,
                        )

                        append_csv(
                            target_path,
                            PLAYER_FIELDS,
                            target_rows,
                        )

                        append_csv(
                            full_matches_path,
                            MATCH_FIELDS,
                            [match_to_row(match, target)],
                        )

                mark_completed(
                    completed_path,
                    match_id,
                    status,
                )

                print(
                    f"[{index}/{len(pending)}] "
                    f"{match_id} | "
                    f"{game_mode} | "
                    f"{lobby_type} | "
                    f"players={len(players)} | "
                    f"position="
                    f"{target_players[0].get('position') if target_players else None} | "
                    f"{status}"
                )

            except Exception as error:
                counts["ERROR"] += 1

                write_jsonl(
                    errors_path,
                    {
                        "match_id": match_id,
                        "error": str(error),
                    },
                )

                mark_completed(
                    completed_path,
                    match_id,
                    "ERROR",
                )

                print(
                    f"[{index}/{len(pending)}] "
                    f"{match_id}: ERROR: {error}"
                )

            if args.delay > 0:
                time.sleep(args.delay)

            if index % 25 == 0:
                print()
                print(
                    "Progress:",
                    index,
                    "/",
                    len(pending),
                )
                print("Current results:", counts)
                print()

    except KeyboardInterrupt:
        print()
        print("Collection interrupted by user.")
        print("Already saved results are preserved.")
        print("You can resume the collection later.")

    # -----------------------------------------
    # STEP 4: SUMMARY
    # -----------------------------------------

    print()
    print("========== COLLECTION SUMMARY ==========")
    print("Account ID:", account_id)
    print("Total matches on STRATZ:", total_matches)
    print("History IDs returned:", len(match_ids))
    print("Pending at start of this run:", len(pending))
    print()

    for status, count in counts.items():
        print(f"{status}: {count}")

    print()
    print("Output files:")
    print("All players:", full_players_path)
    print("Target player:", target_path)
    print("Full matches:", full_matches_path)
    print("Matches without positions:", no_position_path)
    print("Rejected matches:", rejected_path)
    print("Completed IDs:", completed_path)
    print("Errors:", errors_path)

    print()
    print("Collection finished.")


if __name__ == "__main__":
    main()
