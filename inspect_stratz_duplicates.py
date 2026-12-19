
import pandas as pd
from pathlib import Path

folder = Path("data/users/324095662/stratz_v2")

for filename in [
    "target_player.csv",
    "full_matches.csv",
    "match_players.csv",
    "completed_matches.csv",
]:
    path = folder / filename
    df = pd.read_csv(path)

    print("\n" + "=" * 50)
    print(filename)

    col = "match_id" if "match_id" in df.columns else "id" if "id" in df.columns else None

    if col:
        duplicates = df[df.duplicated(col, keep=False)]
        print("Total rows:", len(df))
        print("Unique IDs:", df[col].nunique())
        print("Rows belonging to duplicate IDs:", len(duplicates))
        print("Duplicate IDs:", duplicates[col].nunique())
        print("Examples:")
        print(duplicates[col].value_counts().head(10))
    else:
        print("Columns:", list(df.columns))
        print(df.head(5).to_string(index=False))

print("\nDIAGNOSTICS COMPLETE")
