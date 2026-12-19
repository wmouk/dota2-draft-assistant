
import pandas as pd
from pathlib import Path

folder = Path("data/users/324095662/stratz_v2")

for filename in [
    "target_player.csv",
    "full_matches.csv",
    "match_players.csv",
]:
    df = pd.read_csv(folder / filename)

    print("\n" + "=" * 55)
    print(filename)

    duplicated = df[df.duplicated("match_id", keep=False)]

    identical_groups = 0
    different_groups = 0

    for match_id, group in duplicated.groupby("match_id"):
        if len(group.drop_duplicates()) == 1:
            identical_groups += 1
        else:
            different_groups += 1
            if different_groups <= 5:
                print("\nDifferent duplicate:", match_id)
                print(group.to_string(index=False))

    print("\nIdentical duplicate groups:", identical_groups)
    print("Groups with differences:", different_groups)

print("\nVERIFICATION COMPLETE")
