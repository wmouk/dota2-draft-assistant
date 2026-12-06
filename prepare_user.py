import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Collect Dota 2 player data and build a personal profile."
    )

    parser.add_argument("--account-id", type=int, required=True)
    parser.add_argument("--max-matches", type=int, default=0)
    parser.add_argument("--details-limit", type=int, default=20)
    parser.add_argument("--skip-history", action="store_true")

    args = parser.parse_args()

    if args.account_id <= 0:
        parser.error("--account-id must be positive")

    if args.max_matches < 0 or args.details_limit < 0:
        parser.error("Limits cannot be negative")

    project_dir = Path(__file__).resolve().parent

    collector = project_dir / "collect_user_data.py"
    profiler = project_dir / "personal_profile.py"

    if not collector.exists():
        raise FileNotFoundError(f"Missing file: {collector}")

    if not profiler.exists():
        raise FileNotFoundError(f"Missing file: {profiler}")

    user_dir = Path("data") / "users" / str(args.account_id)

    print("\n" + "=" * 55)
    print(f"PREPARING PROFILE FOR ACCOUNT {args.account_id}")
    print("=" * 55)

    # STEP 1: Collect match history and detailed match data
    print("\n[1/2] Collecting player data...\n")

    command = [
        sys.executable,
        str(collector),
        "--account-id", str(args.account_id),
        "--details-limit", str(args.details_limit),
    ]

    if args.max_matches > 0:
        command.extend(["--max-matches", str(args.max_matches)])

    if args.skip_history:
        command.append("--skip-history")

    subprocess.run(command, cwd=project_dir, check=True)

    # STEP 2: Build personal hero profile
    print("\n[2/2] Building personal profile...\n")

    players_file = user_dir / "match_players.csv"
    profile_dir = user_dir / "profile"

    command = [
        sys.executable,
        str(profiler),
        "--account-id", str(args.account_id),
        "--input", str(players_file),
        "--output-dir", str(profile_dir),
    ]

    if players_file.exists():
        subprocess.run(command, cwd=project_dir, check=True)
    else:
        print("Player data file not found. Profile generation skipped.")

    print("\n" + "=" * 55)
    print("PROFILE PREPARATION COMPLETED")
    print(f"Account ID: {args.account_id}")
    print(f"Profile: {profile_dir}")
    print("=" * 55)


if __name__ == "__main__":
    main()
