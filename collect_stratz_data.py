
import pandas as pd
from pathlib import Path

folder = Path("data/users/324095662/stratz_v2")

files = [
    "match_players.csv",
    "target_player.csv",
    "full_matches.csv",
    "matches_without_positions.csv",
    "rejected_matches.csv",
    "completed_matches.csv",
]

for filename in files:
    path = folder / filename

    if not path.exists():
        print(f"\n{filename}: FILE NOT FOUND")
        continue

    df = pd.read_csv(path)

    match_column = "match_id" if "match_id" in df.columns else "id" if "id" in df.columns else None

    print(f"\n{'=' * 55}")
    print(filename)
    print("Rows:", len(df))

    if match_column:
        print("Unique matches:", df[match_column].nunique())

    if filename == "target_player.csv":
        print("\nPosition distribution:")
        print(df["position"].value_counts(dropna=False))

        print("\nGame mode distribution:")
        if "game_mode" in df.columns:
            print(df["game_mode"].value_counts(dropna=False))

    if filename == "match_players.csv":
        print("\nAll player positions:")
        print(df["position"].value_counts(dropna=False))

print("\nCHECK COMPLETE")
