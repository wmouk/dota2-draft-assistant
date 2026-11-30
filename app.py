import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

HERO_STATS_URL = "https://api.opendota.com/api/heroStats"
MODEL_PATH = Path("models/draft_model.joblib")
INFO_PATH = Path("models/model_info.json")

st.set_page_config(
    page_title="Dota 2 Draft Assistant",
    page_icon="⚔️",
    layout="wide",
)

st.title("⚔️ Dota 2 Draft Assistant")
st.caption("Machine-learning-based hero recommendations for completing a team draft.")

@st.cache_data(ttl=3600, show_spinner=False)
def load_heroes():
    response = requests.get(HERO_STATS_URL, timeout=30)
    response.raise_for_status()
    heroes = response.json()
    return sorted(heroes, key=lambda hero: hero["localized_name"])


@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists() or not INFO_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    info = json.loads(INFO_PATH.read_text(encoding="utf-8"))
    return model, info


def encode_draft(radiant_ids, dire_ids, hero_ids):
    index = {hero_id: i for i, hero_id in enumerate(hero_ids)}
    n = len(hero_ids)
    x = np.zeros(2 * n, dtype=np.float32)

    for hero_id in radiant_ids:
        if hero_id in index:
            x[index[hero_id]] = 1.0

    for hero_id in dire_ids:
        if hero_id in index:
            x[n + index[hero_id]] = 1.0

    return x.reshape(1, -1)


def radiant_win_probability(model, x):
    class_index = list(model.classes_).index(1)
    return float(model.predict_proba(x)[0, class_index])


def recommend_heroes(model, hero_ids, radiant, dire, target_team, heroes_by_id):
    available = [
        hero_id for hero_id in hero_ids
        if hero_id not in set(radiant) and hero_id not in set(dire)
    ]

    results = []
    for candidate_id in available:
        if target_team == "Radiant":
            candidate_radiant = radiant + [candidate_id]
            candidate_dire = dire
        else:
            candidate_radiant = radiant
            candidate_dire = dire + [candidate_id]

        x = encode_draft(candidate_radiant, candidate_dire, hero_ids)
        p_radiant = radiant_win_probability(model, x)
        p_target = p_radiant if target_team == "Radiant" else 1.0 - p_radiant

        hero = heroes_by_id[candidate_id]
        results.append({
            "hero_id": candidate_id,
            "hero": hero["localized_name"],
            "score": p_target,
            "roles": ", ".join(hero.get("roles", [])),
        })

    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:5]


try:
    heroes = load_heroes()
except requests.RequestException as exc:
    st.error(f"Could not load the hero list from OpenDota: {exc}")
    st.info("Check your internet connection and reload the app.")
    st.stop()

heroes_by_id = {int(hero["id"]): hero for hero in heroes}
hero_ids = sorted(heroes_by_id.keys())
hero_names = {int(hero["id"]): hero["localized_name"] for hero in heroes}

model, model_info = load_model()

if model is None:
    st.warning("The trained model was not found.")
    st.markdown(
        "Run the data collection and training scripts first:\n\n"
        "```bash\n"
        "python collect_data.py --target 5000\n"
        "python train_model.py\n"
        "streamlit run app.py\n"
        "```"
    )
    st.stop()

st.sidebar.header("Model information")
st.sidebar.write(f"**Algorithm:** {model_info.get('model', 'Unknown')}")
st.sidebar.write(f"**Training matches:** {model_info.get('train_matches', 'Unknown'):,}")
st.sidebar.write(f"**Test matches:** {model_info.get('test_matches', 'Unknown'):,}")
if "accuracy" in model_info:
    st.sidebar.metric("Test accuracy", f"{model_info['accuracy']:.1%}")
if "roc_auc" in model_info:
    st.sidebar.metric("Test ROC-AUC", f"{model_info['roc_auc']:.3f}")

st.info(
    "Select the heroes already picked by both teams. For a recommendation, "
    "one team must have exactly 4 heroes and the opposing team must have 5."
)

# Read the previous widget values before creating the widgets.
# Streamlit executes this script from top to bottom on every interaction.
if "radiant_picks" not in st.session_state:
    st.session_state["radiant_picks"] = []
if "dire_picks" not in st.session_state:
    st.session_state["dire_picks"] = []

# Keep any retained selections valid when the opposite team's options change.
previous_dire = st.session_state["dire_picks"]
radiant_options = [hero_id for hero_id in hero_ids if hero_id not in previous_dire]
st.session_state["radiant_picks"] = [
    hero_id for hero_id in st.session_state["radiant_picks"]
    if hero_id in radiant_options
]

left, right = st.columns(2)

with left:
    st.subheader("🟢 Radiant")
    radiant_selected = st.multiselect(
        "Radiant heroes",
        options=radiant_options,
        format_func=lambda hero_id: hero_names[hero_id],
        max_selections=5,
        key="radiant_picks",
        help="Select up to five different heroes. Heroes picked by Dire are excluded.",
    )

# Build Dire's options only after Radiant's current selection is known.
dire_options = [hero_id for hero_id in hero_ids if hero_id not in radiant_selected]
st.session_state["dire_picks"] = [
    hero_id for hero_id in st.session_state["dire_picks"]
    if hero_id in dire_options
]

with right:
    st.subheader("🔴 Dire")
    dire_selected = st.multiselect(
        "Dire heroes",
        options=dire_options,
        format_func=lambda hero_id: hero_names[hero_id],
        max_selections=5,
        key="dire_picks",
        help="Select up to five different heroes. Heroes picked by Radiant are excluded.",
    )

# Defensive validation in case widget state was retained from an older app version.
if set(radiant_selected) & set(dire_selected):
    st.error("A hero cannot be selected by both teams. Change the draft and try again.")
    st.stop()

st.divider()

radiant_count = len(radiant_selected)
dire_count = len(dire_selected)

col1, col2 = st.columns(2)
col1.metric("Radiant picks", f"{radiant_count}/5")
col2.metric("Dire picks", f"{dire_count}/5")

target_options = []
if radiant_count == 4 and dire_count == 5:
    target_options.append("Radiant")
if dire_count == 4 and radiant_count == 5:
    target_options.append("Dire")

if target_options:
    target_team = target_options[0]
    st.subheader(f"Recommended picks for {target_team}")
    st.caption("The model evaluates every unselected hero and ranks candidates by predicted team win probability.")

    with st.spinner("Evaluating available heroes..."):
        recommendations = recommend_heroes(
            model=model,
            hero_ids=hero_ids,
            radiant=radiant_selected,
            dire=dire_selected,
            target_team=target_team,
            heroes_by_id=heroes_by_id,
        )

    if recommendations:
        for rank, item in enumerate(recommendations, start=1):
            c1, c2, c3 = st.columns([0.6, 3, 1.2])
            c1.markdown(f"### #{rank}")
            c2.markdown(f"**{item['hero']}**")
            c2.caption(f"Roles: {item['roles'] or 'Not specified'}")
            c3.metric("Predicted win probability", f"{item['score']:.1%}")
            if rank < len(recommendations):
                st.divider()

        st.caption(
            "Scores are model estimates based on historical draft patterns, "
            "not guarantees of match outcomes or causal estimates of hero strength."
        )
    else:
        st.warning("No candidates available.")
elif radiant_count == 5 and dire_count == 5:
    st.success("Both drafts are complete. There is no empty slot to recommend.")
elif radiant_count == 4 and dire_count == 4:
    st.warning(
        "Both teams have one empty slot. Complete one team's fifth pick first; "
        "the model needs a complete opposing draft to evaluate candidates."
    )
else:
    st.warning(
        "To generate recommendations, select exactly 4 heroes for one team "
        "and all 5 heroes for the opposing team."
    )

with st.expander("How does the model work?"):
    st.markdown(
        """
        1. Historical matches are represented as two hero one-hot vectors.
        2. A Random Forest classifier learns to predict whether Radiant wins.
        3. For each unselected hero, the app temporarily adds that hero to the
           team with four picks.
        4. The model predicts the team's win probability for each candidate.
        5. The app displays the five candidates with the highest predicted probability.

        The current prototype does not account for pick order, player roles,
        player skill, bans, or patch-specific changes. These are possible extensions.
        """
    )
