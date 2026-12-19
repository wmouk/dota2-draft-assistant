
import argparse
import re
import subprocess
import sys


def extract_number(pattern, text, default=None):
    match = re.search(pattern, text, re.IGNORECASE)
    return int(match.group(1)) if match else default


def main():
    parser = argparse.ArgumentParser(
        description="Automatically collect player match details in batches."
    )
    parser.add_argument("--account-id", type=int, default=324095662)
    parser.add_argument("--target", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=20)
    args = parser.parse_args()

    total_parsed = None

    print("=" * 60)
    print("AUTOMATIC DOTA 2 MATCH COLLECTION")
    print("=" * 60)
    print(f"Account ID: {args.account_id}")
    print(f"Target parsed matches: {args.target}")
    print(f"Batch size: {args.batch_size}")
    print()

    while True:
        print("\nStarting next batch...")
        print("-" * 60)

        command = [
            sys.executable,
            "collect_user_data.py",
            "--account-id", str(args.account_id),
            "--skip-history",
            "--details-limit", str(args.batch_size),
        ]

        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace"
        )

        output = result.stdout
        print(output, end="")

        if result.returncode != 0:
            print("\nERROR: Collector exited with an error.")
            print("Stopping automatic collection.")
            break

        if re.search(r"429|rate.?limit|too many requests", output, re.I):
            print("\nRATE LIMIT DETECTED.")
            print("Stopping to avoid further API requests.")
            break

        already = extract_number(r"Already parsed:\s*(\d+)", output)
        parsed = extract_number(r"Parsed this run:\s*(\d+)", output)
        failed = extract_number(r"Failed this run:\s*(\d+)", output)

        if parsed is None:
            print("\nCould not read collection statistics.")
            print("Stopping for safety.")
            break

        if total_parsed is None:
            total_parsed = already if already is not None else 0

        total_parsed += parsed

        print("\n" + "=" * 60)
        print(f"TOTAL SUCCESSFULLY PARSED: {total_parsed}")
        print(f"TARGET: {args.target}")
        print("=" * 60)

        if failed is None:
            print("Could not read failed count. Stopping for inspection.")
            break

        if failed > 0:
            print(f"\n{failed} matches failed in this batch.")
            print("Stopping so we can inspect the failures.")
            break

        if total_parsed >= args.target:
            print("\nTARGET REACHED!")
            break

        if parsed == 0:
            print("\nNo new matches were parsed.")
            print("Stopping to avoid an endless loop.")
            break

        print("\nNext batch will start automatically...")

    print("\nCOLLECTION SESSION FINISHED.")
    if total_parsed is not None:
        print(f"Successfully parsed during this session: {total_parsed}")
    print("Your downloaded data remains saved.")


if __name__ == "__main__":
    main()
