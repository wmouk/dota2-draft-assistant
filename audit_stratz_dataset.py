
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/users/324095662/stratz_v2")

players_path = DATA_DIR / "match_players.csv"
target_path = DATA_DIR / "target_player.csv"

players = pd.read_csv(players_path)
target = pd.read_csv(target_path)

print("=" * 60)
print("STRATZ DATASET AUDIT")
print("=" * 60)

# 1. Общая информация
print("\n1. DATASET SIZE")
print("Player rows:", len(players))
print("Unique matches:", players["match_id"].nunique())
print("Target rows:", len(target))

# 2. Проверка структуры матчей
print("\n2. PLAYERS PER MATCH")
counts = players.groupby("match_id")["account_id"].nunique()
print(counts.value_counts().sort_index())

# 3. Распределение позиций
print("\n3. POSITION DISTRIBUTION")
print(players["position"].value_counts(dropna=False))

# 4. Распределение героев по позициям
print("\n4. HEROES PER POSITION")
hero_counts = (
    players.groupby(["position", "hero_id"])
    .size()
    .reset_index(name="matches")
)

for position in sorted(players["position"].dropna().unique()):
    subset = hero_counts[hero_counts["position"] == position]
    print(f"\n{position}:")
    print("Unique heroes:", len(subset))
    print("Top 15 heroes:")
    print(
        subset.sort_values("matches", ascending=False)
        .head(15)
        .to_string(index=False)
    )

# 5. Win rate по героям и позициям
print("\n5. HERO WIN RATES BY POSITION")

stats = (
    players.groupby(["position", "hero_id"])
    .agg(
        matches=("match_id", "count"),
        wins=("is_victory", "sum")
    )
    .reset_index()
)

stats["win_rate"] = stats["wins"] / stats["matches"] * 100

for position in sorted(stats["position"].dropna().unique()):
    subset = stats[
        (stats["position"] == position) &
        (stats["matches"] >= 10)
    ].sort_values("win_rate", ascending=False)

    print(f"\n{position} — TOP 10 (minimum 10 matches):")
    print(
        subset.head(10)[
            ["hero_id", "matches", "wins", "win_rate"]
        ].round(2).to_string(index=False)
    )

# 6. Проверка пропусков
print("\n6. MISSING VALUES")
print(players.isnull().sum())

# 7. Проверка повторных записей
print("\n7. DUPLICATES")
print(
    "Duplicate match-player pairs:",
    players.duplicated(["match_id", "account_id"]).sum()
)

print("\nAUDIT COMPLETE")
