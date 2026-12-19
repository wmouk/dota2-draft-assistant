
import pandas as pd
from pathlib import Path

path = Path("data/users/324095662/stratz_v2/match_players.csv")
df = pd.read_csv(path)

print("TOTAL ROWS:", len(df))
print("UNIQUE MATCHES:", df["match_id"].nunique())

# Проверяем повторения одного игрока в одном матче
duplicates = df[df.duplicated(
    ["match_id", "account_id"], keep=False
)]

print("\nDUPLICATE MATCH + PLAYER RECORDS:", len(duplicates))
print("Affected matches:", duplicates["match_id"].nunique())

if len(duplicates):
    print(duplicates.head(20).to_string(index=False))

# Проверяем количество игроков в каждом матче
players_per_match = df.groupby("match_id")["account_id"].nunique()

print("\nPLAYERS PER MATCH:")
print(players_per_match.value_counts().sort_index())

# Проверяем полные повторы строк
exact_duplicates = df[df.duplicated(keep=False)]

print("\nEXACT DUPLICATE ROWS:", len(exact_duplicates))

print("\nCHECK COMPLETE")
