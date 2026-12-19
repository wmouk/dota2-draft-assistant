import shutil
from pathlib import Path
import pandas as pd

BASE = Path("data/users/324095662/stratz_v2")

FILES = [
    "match_players.csv",
    "target_player.csv",
    "full_matches.csv",
]

for filename in FILES:
    path = BASE / filename

    if not path.exists():
        print(f"\nFILE NOT FOUND: {filename}")
        continue

    df = pd.read_csv(path)

    # Резервная копия исходного файла
    backup = path.with_name(path.stem + "_backup.csv")
    shutil.copy2(path, backup)

    before = len(df)

    # Удаляем только полностью идентичные строки
    df = df.drop_duplicates()

    after = len(df)
    removed = before - after

    df.to_csv(path, index=False)

    print(f"\nFILE: {filename}")
    print(f"Before: {before}")
    print(f"After: {after}")
    print(f"Removed duplicates: {removed}")
    print(f"Backup: {backup}")

print("\nCLEANUP COMPLETE")