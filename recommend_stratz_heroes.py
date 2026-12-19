
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests


MODEL_PATH = Path("models/stratz_position_model.joblib")
USER_DATA_DIR = Path("data/users")

POSITIONS = {
    "1": "POSITION_1",
    "2": "POSITION_2",
    "3": "POSITION_3",
    "4": "POSITION_4",
    "5": "POSITION_5",
}

# Temporary position eligibility rules.
MIN_POSITION_MATCHES = 25
MIN_POSITION_SHARE = 0.20

# Personal statistics influence the final score by at most 20%.
PERSONAL_MAX_WEIGHT = 0.20
PERSONAL_PRIOR_WEIGHT = 20
PERSONAL_FULL_WEIGHT_MATCHES = 30


def parse_bool(value):
    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    value = str(value).strip().lower()
    return value in ("true", "1", "yes", "y")


def parse_hero_list(value):
    if not value:
        return []

    result = []

    for item in value.split(","):
        item = item.strip()

        if item:
            try:
                result.append(int(item))
            except ValueError:
                raise ValueError(
                    f"Некорректный ID героя: {item}"
                )

    return result


def load_hero_names():
    url = "https://api.opendota.com/api/heroStats"

    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()

        heroes = response.json()

        return {
            int(hero["id"]): hero["localized_name"]
            for hero in heroes
        }

    except Exception as error:
        print(
            f"Не удалось загрузить названия героев: {error}"
        )
        return {}


def get_position_counts(artifact, position):
    counts = artifact.get("position_hero_counts", {})

    position_counts = {}
    total_counts = {}

    for key, value in counts.items():

        if not isinstance(key, tuple) or len(key) != 2:
            continue

        pos, hero_id = key

        hero_id = int(hero_id)
        count = int(value)

        total_counts[hero_id] = (
            total_counts.get(hero_id, 0) + count
        )

        if str(pos) == position:
            position_counts[hero_id] = count

    return position_counts, total_counts


def build_features(
    position,
    candidate_hero,
    allies,
    enemies,
    is_radiant,
    hero_to_index,
    hero_count,
):
    features = np.zeros(
        5 + 3 * hero_count + 3,
        dtype=np.float32,
    )

    position_index = int(position.split("_")[1]) - 1

    features[position_index] = 1.0

    candidate_offset = 5
    ally_offset = 5 + hero_count
    enemy_offset = 5 + 2 * hero_count
    counts_offset = 5 + 3 * hero_count

    if candidate_hero in hero_to_index:
        index = hero_to_index[candidate_hero]
        features[candidate_offset + index] = 1.0

    for hero_id in allies:
        if hero_id in hero_to_index:
            index = hero_to_index[hero_id]
            features[ally_offset + index] = 1.0

    for hero_id in enemies:
        if hero_id in hero_to_index:
            index = hero_to_index[hero_id]
            features[enemy_offset + index] = 1.0

    features[counts_offset] = min(len(allies), 4) / 4.0
    features[counts_offset + 1] = min(len(enemies), 5) / 5.0
    features[counts_offset + 2] = (
        1.0 if is_radiant else 0.0
    )

    return features.reshape(1, -1)


def load_personal_stats(account_id, position):
    if not account_id:
        return {}

    target_path = (
        USER_DATA_DIR
        / str(account_id)
        / "stratz_v2"
        / "target_player.csv"
    )

    if not target_path.exists():

        print(
            f"\nЛичные данные для Steam ID {account_id} не найдены."
        )

        print(f"Ожидаемый файл: {target_path}")

        print(
            "Рекомендации будут построены без "
            "персональной статистики."
        )

        return {}

    try:
        df = pd.read_csv(target_path)

    except Exception as error:

        print(
            f"Не удалось прочитать личную статистику: {error}"
        )

        return {}

    required_columns = {
        "hero_id",
        "position",
        "is_victory",
    }

    if not required_columns.issubset(df.columns):

        print(
            "В target_player.csv отсутствуют необходимые столбцы."
        )

        return {}

    df["hero_id"] = pd.to_numeric(
        df["hero_id"],
        errors="coerce",
    )

    df["is_victory"] = df["is_victory"].apply(parse_bool)

    df = df.dropna(
        subset=["hero_id", "position"]
    )

    df = df[
        df["position"].astype(str) == position
    ]

    if df.empty:

        print(
            f"Нет личных матчей для {position}."
        )

        return {}

    stats = {}

    for hero_id, group in df.groupby("hero_id"):

        matches = len(group)
        wins = int(group["is_victory"].sum())

        stats[int(hero_id)] = {
            "matches": matches,
            "wins": wins,
            "losses": matches - wins,
            "win_rate": wins / matches,
        }

    print(
        f"Личная статистика загружена: "
        f"{len(df)} матчей на позиции {position}."
    )

    return stats


def calculate_personal_score(personal):
    matches = personal["matches"]
    wins = personal["wins"]

    prior = 0.5

    smoothed_score = (
        wins + prior * PERSONAL_PRIOR_WEIGHT
    ) / (
        matches + PERSONAL_PRIOR_WEIGHT
    )

    personal_weight = min(
        PERSONAL_MAX_WEIGHT,
        PERSONAL_MAX_WEIGHT
        * matches / PERSONAL_FULL_WEIGHT_MATCHES,
    )

    return smoothed_score, personal_weight


def main():

    parser = argparse.ArgumentParser(
        description=(
            "STRATZ Dota 2 position-based hero recommender"
        )
    )

    parser.add_argument(
        "--position",
        required=True,
        choices=["1", "2", "3", "4", "5"],
        help="Твоя позиция: 1–5",
    )

    parser.add_argument(
        "--team",
        default="radiant",
        choices=["radiant", "dire"],
        help="Твоя команда: radiant или dire",
    )

    parser.add_argument(
        "--allies",
        default="",
        help="ID союзников через запятую",
    )

    parser.add_argument(
        "--enemies",
        default="",
        help="ID противников через запятую",
    )

    parser.add_argument(
        "--account-id",
        default=None,
        help="Steam ID для учета личной статистики",
    )

    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Количество рекомендаций",
    )

    args = parser.parse_args()

    if args.top < 1:
        raise ValueError(
            "--top должен быть положительным числом."
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Модель не найдена: {MODEL_PATH}"
        )

    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]

    hero_ids = [
        int(hero_id)
        for hero_id in artifact["hero_ids"]
    ]

    hero_to_index = {
        hero_id: index
        for index, hero_id in enumerate(hero_ids)
    }

    position = POSITIONS[args.position]

    allies = parse_hero_list(args.allies)
    enemies = parse_hero_list(args.enemies)

    is_radiant = args.team == "radiant"

    if len(allies) > 4:
        raise ValueError(
            "Можно указать максимум 4 союзников."
        )

    if len(enemies) > 5:
        raise ValueError(
            "Можно указать максимум 5 противников."
        )

    if len(set(allies)) != len(allies):
        raise ValueError(
            "В списке союзников есть повторяющиеся герои."
        )

    if len(set(enemies)) != len(enemies):
        raise ValueError(
            "В списке противников есть повторяющиеся герои."
        )

    if set(allies) & set(enemies):
        raise ValueError(
            "Один герой не может быть одновременно союзником "
            "и противником."
        )

    unknown_heroes = [
        hero_id
        for hero_id in allies + enemies
        if hero_id not in hero_to_index
    ]

    if unknown_heroes:
        raise ValueError(
            "Неизвестные ID героев модели: "
            f"{sorted(set(unknown_heroes))}"
        )

    personal_stats = load_personal_stats(
        args.account_id,
        position,
    )

    position_counts, total_counts = get_position_counts(
        artifact,
        position,
    )

    eligible_heroes = set()

    for hero_id, position_matches in position_counts.items():

        all_matches = total_counts.get(hero_id, 0)

        if all_matches == 0:
            continue

        position_share = (
            position_matches / all_matches
        )

        if (
            position_matches >= MIN_POSITION_MATCHES
            and position_share >= MIN_POSITION_SHARE
        ):

            eligible_heroes.add(hero_id)

    print("\nPOSITION FILTER:")
    print(
        f"Minimum matches: {MIN_POSITION_MATCHES}"
    )
    print(
        f"Minimum position share: "
        f"{MIN_POSITION_SHARE:.0%}"
    )
    print(
        f"Eligible heroes: {len(eligible_heroes)}"
    )

    already_picked = set(allies) | set(enemies)

    candidates = [
        hero_id
        for hero_id in hero_ids
        if (
            hero_id in eligible_heroes
            and hero_id not in already_picked
        )
    ]

    if not candidates:
        raise RuntimeError(
            "Нет доступных героев для выбранной позиции."
        )

    results = []

    for hero_id in candidates:

        features = build_features(
            position=position,
            candidate_hero=hero_id,
            allies=allies,
            enemies=enemies,
            is_radiant=is_radiant,
            hero_to_index=hero_to_index,
            hero_count=len(hero_ids),
        )

        probabilities = model.predict_proba(features)[0]

        classes = list(model.classes_)

        if True in classes:
            win_index = classes.index(True)

        elif 1 in classes:
            win_index = classes.index(1)

        else:
            raise RuntimeError(
                f"Не найдена положительная метка победы: {classes}"
            )

        model_score = float(
            probabilities[win_index]
        )

        personal = personal_stats.get(hero_id)

        if personal:

            personal_score, personal_weight = (
                calculate_personal_score(personal)
            )

            final_score = (
                model_score * (1 - personal_weight)
                + personal_score * personal_weight
            )

        else:

            personal_score = None
            personal_weight = 0.0
            final_score = model_score

        results.append({
            "hero_id": hero_id,
            "model_score": model_score,
            "personal_score": personal_score,
            "personal_weight": personal_weight,
            "personal_matches": (
                personal["matches"] if personal else 0
            ),
            "personal_win_rate": (
                personal["win_rate"] if personal else None
            ),
            "final_score": final_score,
        })

    results.sort(
        key=lambda item: item["final_score"],
        reverse=True,
    )

    hero_names = load_hero_names()

    print("\n" + "=" * 72)
    print("STRATZ HERO RECOMMENDATIONS")
    print("=" * 72)

    print(f"Позиция:       {position}")
    print(f"Команда:       {args.team.upper()}")
    print(
        f"Союзники:      {allies if allies else 'не указаны'}"
    )
    print(
        f"Противники:    {enemies if enemies else 'не указаны'}"
    )
    print(
        f"Steam ID:      {args.account_id or 'не указан'}"
    )

    print(f"Кандидатов:    {len(candidates)}")

    print("-" * 72)

    print(
        f"{'#':<4}"
        f"{'Герой':<22}"
        f"{'Модель':>10}"
        f"{'Личный WR':>12}"
        f"{'Матчи':>9}"
    )

    print("-" * 72)

    for index, item in enumerate(
        results[:args.top],
        start=1,
    ):

        hero_id = item["hero_id"]

        name = hero_names.get(
            hero_id,
            f"Hero ID {hero_id}",
        )

        model_percent = (
            item["model_score"] * 100
        )

        if item["personal_win_rate"] is None:
            personal_text = "-"
        else:
            personal_text = (
                f"{item['personal_win_rate'] * 100:.1f}%"
            )

        print(
            f"{index:<4}"
            f"{name:<22}"
            f"{model_percent:>9.1f}%"
            f"{personal_text:>12}"
            f"{item['personal_matches']:>9}"
        )

    print("-" * 72)

    print(
        "\nПримечание: модель оценивает статистическую связь "
        "героя и контекста с победой. Это не гарантия результата."
    )


if __name__ == "__main__":
    main()
