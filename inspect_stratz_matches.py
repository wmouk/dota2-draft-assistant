
import os
import time
import requests
from collections import Counter

API_URL = "https://api.stratz.com/graphql"

HEADERS = {
    "Authorization": "Bearer " + os.environ.get("STRATZ_TOKEN", ""),
    "Content-Type": "application/json",
    "GraphQL-Require-Preflight": "true",
}

ACCOUNT_ID = 324095662
LIMIT = 100
DELAY = 0.4

HISTORY_QUERY = """
query($id: Long!, $take: Int!) {
    player(steamAccountId: $id) {
        matches(request: {take: $take}) {
            id
        }
    }
}
"""

MATCH_QUERY = """
query($id: Long!) {
    match(id: $id) {
        id
        gameMode
        lobbyType
        players {
            steamAccountId
            position
            heroId
        }
    }
}
"""


def request(query, variables):
    response = requests.post(
        API_URL,
        headers=HEADERS,
        json={"query": query, "variables": variables},
        timeout=40,
    )
    response.raise_for_status()
    data = response.json()

    if data.get("errors"):
        raise RuntimeError(str(data["errors"]))

    return data["data"]


def main():
    if not HEADERS["Authorization"] or HEADERS["Authorization"] == "Bearer ":
        raise SystemExit("STRATZ_TOKEN is missing")

    history = request(
        HISTORY_QUERY,
        {"id": ACCOUNT_ID, "take": LIMIT},
    )

    matches = history["player"]["matches"]

    print("Matches to inspect:", len(matches))

    mode_counts = Counter()
    lobby_counts = Counter()
    quality_counts = Counter()

    for index, item in enumerate(matches, start=1):
        match_id = item["id"]

        try:
            data = request(MATCH_QUERY, {"id": match_id})
            match = data.get("match")

            if not match:
                print(f"[{index}/{len(matches)}] {match_id}: NOT FOUND")
                quality_counts["NOT_FOUND"] += 1
                continue

            players = match.get("players") or []
            positioned = sum(
                1 for p in players
                if p.get("position") in {
                    "POSITION_1", "POSITION_2", "POSITION_3",
                    "POSITION_4", "POSITION_5"
                }
            )

            mode = match.get("gameMode") or "UNKNOWN"
            lobby = match.get("lobbyType") or "UNKNOWN"

            mode_counts[mode] += 1
            lobby_counts[lobby] += 1

            complete = len(players) == 10 and positioned == 10

            if complete:
                quality = "FULL"
            elif len(players) == 10:
                quality = "10_PLAYERS_NO_POSITIONS"
            else:
                quality = "PARTIAL"

            quality_counts[quality] += 1

            print(
                f"[{index}/{len(matches)}] {match_id} | "
                f"{mode} | {lobby} | "
                f"players={len(players)} | "
                f"positions={positioned}/10 | {quality}"
            )

        except Exception as error:
            quality_counts["ERROR"] += 1
            print(f"[{index}/{len(matches)}] {match_id}: ERROR: {error}")

        time.sleep(DELAY)

    print("\n========== SUMMARY ==========")
    print("\nGAME MODES:")
    for key, value in mode_counts.most_common():
        print(f"{key}: {value}")

    print("\nLOBBY TYPES:")
    for key, value in lobby_counts.most_common():
        print(f"{key}: {value}")

    print("\nDATA QUALITY:")
    for key, value in quality_counts.most_common():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
