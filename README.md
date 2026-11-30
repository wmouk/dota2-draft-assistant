# Dota 2 Draft Assistant

A Streamlit prototype that recommends the fifth hero for a Dota 2 team using a machine-learning model trained on historical match drafts.

## Features

- Select up to five heroes for Radiant and Dire.
- Heroes selected by one team are excluded from the other team's options.
- Recommend the fifth hero when one team has four picks and the opponent has five.
- Rank all available candidates using predicted team win probability.
- Display model evaluation metrics.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**Linux/macOS**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 1. Collect match data

```bash
python collect_data.py --target 5000
```

The script saves valid public matches to `data/matches.csv`. You can increase the target, for example to 10000.

## 2. Train the model

```bash
python train_model.py
```

The trained model and evaluation information are saved in `models/`.

## 3. Run the application

```bash
streamlit run app.py
```

## How the model works

Each match is represented by two one-hot encoded vectors: one for Radiant's five heroes and one for Dire's five heroes. A Random Forest classifier predicts the probability that Radiant wins.

For a recommendation, the application tests each unselected hero as the fifth pick, calculates the predicted probability for the team being completed, and returns the top five candidates.

The training script also augments each match by swapping Radiant and Dire and inverting the winner label.

## Important limitations

- The first version does not model pick order, bans, player roles, player skill, or patch-specific changes.
- The model learns associations in historical drafts; its recommendations are not causal proof that a hero improves win probability.
- Public match data may be incomplete or biased toward the matches available through OpenDota.
- Accuracy and probability calibration should be evaluated on a time-separated test set.
- Do not interpret the displayed probability as a guaranteed chance of winning an individual match.

## Suggested improvements

1. Compare Random Forest with Logistic Regression and XGBoost.
2. Add patch and rank-bracket filters.
3. Add role constraints and lane compatibility.
4. Evaluate ranking quality with NDCG@5 and compare against a simple hero win-rate baseline.
5. Add explanations based on matchup and synergy statistics.
