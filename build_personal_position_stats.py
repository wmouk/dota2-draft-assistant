
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/users/324095662/stratz_v2")

INPUT = DATA_DIR / "target_player.csv"
OUTPUT = DATA_DIR / "personal_position_stats.csv"

df = pd.read_csv(INPUT)

# Поддержка обоих вариантов названий столбцов
hero_col = "hero_id" if "hero_id" in df.columns else "target_hero_id"
win_col = "is_victory" if "is_victory" in df.columns else "target_win"

required = ["position", hero_col, win_col]
missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required).copy()

df[win_col] = (
    df[win_col].astype(str).str.lower()
    .map({"true": 1, "false": 0, "1": 1, "0": 0})
)

df = df.dropna(subset=[win_col])
df[win_col] = df[win_col].astype(int)

stats = (
    df.groupby(["position", hero_col])
    .agg(
        matches=(win_col, "count"),
        wins=(win_col, "sum")
    )
    .reset_index()
)

stats["losses"] = stats["matches"] - stats["wins"]
stats["win_rate"] = stats["wins"] / stats["matches"]

# Сглаживание Win Rate с учётом среднего результата на позиции
position_rates = (
    df.groupby("position")[win_col]
    .mean()
    .to_dict()
)

prior_weight = 20

stats["position_average"] = stats["position"].map(position_rates)

stats["smoothed_win_rate"] = (
    stats["wins"] +
    stats["position_average"] * prior_weight
) / (stats["matches"] + prior_weight)

stats = stats.sort_values(
    ["position", "smoothed_win_rate"],
    ascending=[True, False]
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
stats.to_csv(OUTPUT, index=False)

print("PERSONAL POSITION STATS CREATED")
print("Total hero-position combinations:", len(stats))
print("Output:", OUTPUT)

for position in sorted(stats["position"].unique()):
    subset = stats[stats["position"] == position]

    print(f"\n{position}")
    print(
        subset.head(10)[
            ["hero_id" if "hero_id" in subset.columns else hero_col,
             "matches", "wins", "win_rate", "smoothed_win_rate"]
        ].to_string(index=False)
    )
