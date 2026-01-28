# DebateML

**Predicting competitive debate outcomes using NLP, Elo ratings, and gradient boosting.**

I built this because I kept wondering whether some debate motions are just inherently unfair. After placing 3rd at the World Individual Debating and Public Speaking Championships and coaching 100+ debaters, I had plenty of opinions about which motions favor prop or opp — but zero data to back it up. So I decided to find out.

This project takes 540+ debates from the 2024 and 2025 World Schools Debating Championships and combines Elo ratings (to measure team strength), sentence embeddings (to understand what a motion is about), and XGBoost (to predict who wins).

---

## Problem

Debate adjudication assumes motions are balanced — neither side has a built-in advantage. But anyone who's debated knows that's not always true. Some topics just lend themselves to one side. Without data, though, it's all anecdotal. Tournaments can't improve their motion-setting process without real feedback.

## Solution

DebateML tackles this two ways:

1. **Outcome Prediction** — Given a motion and two teams' Elo ratings, predict which side wins
2. **Motion Bias Detection** — Compare actual win rates vs. Elo-expected rates to isolate the motion's effect from team skill

### How it works

```
Motion Text ──> Sentence Transformers (all-MiniLM-L6-v2) ──> 384-dim embedding ──┐
                                                                                   ├──> XGBoost ──> P(Prop Wins)
Team Names ──> Elo Rating System (K=32) ──> Elo features ────────────────────────┘
                                                     ^
                                          Round number, elimination flag,
                                          word count, tournament year
```

## Dataset

| Field | Description |
|-------|-------------|
| Source | World Schools Debating Championship (WSDC) |
| Years | 2024, 2025 |
| Debates | ~540 |
| Teams | 60+ national teams |
| Rounds | Preliminary (1-8) + Elimination (Double-Octofinals through Grand Final) |
| Columns | Motion text, team names, round, result, adjudicator panels |

## Key Findings

*Fill these in after running `python train.py`:*

- **Proposition wins ~X%** of all debates
- **Top Elo-rated teams**: (TBD)
- **Most prop-biased motion**: (TBD)
- **Most opp-biased motion**: (TBD)
- **Model accuracy**: (TBD)
- **Model AUC**: (TBD)

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Elo Ratings | Custom implementation (K=32, baseline 1500) |
| Text Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Classifier | XGBoost |
| Feature Engineering | scikit-learn, pandas, NumPy |
| Experiment Tracking | MLflow |
| Web App | Streamlit |
| Charts | Plotly |
| Containerization | Docker + Docker Compose |
| CI/CD | GitHub Actions |

## Quick Start

### Run locally

```bash
git clone https://github.com/yourusername/DebateML.git
cd DebateML
pip install -r requirements.txt

python train.py          # trains the model
streamlit run app.py     # launches the dashboard
```

### Run with Docker

```bash
docker compose up --build
```

App will be at `http://localhost:8501`.

## Project Structure

```
DebateML/
├── app.py                  # Streamlit dashboard
├── train.py                # Training pipeline
├── src/
│   ├── elo.py              # Elo rating system
│   ├── embeddings.py       # Motion embeddings (Sentence Transformers)
│   ├── features.py         # Feature engineering
│   ├── model.py            # XGBoost training/eval
│   └── analysis.py         # Bias analysis, upsets, team stats
├── data/
│   └── WSDC Data - Sheet1.csv
├── models/                 # Saved artifacts (from train.py)
├── logs/                   # Prediction logs
├── .github/workflows/
│   └── deploy.yml          # CI pipeline
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## App Tabs

| Tab | What it does |
|-----|-------------|
| **Predict Outcome** | Enter a motion + Elo ratings, get a win probability and similar motions |
| **Motion Bias** | Pick a motion, see actual vs. expected prop win rate and bias verdict |
| **Team Explorer** | Look up any team's Elo trajectory, record, and round-by-round results |
| **Insights** | Feature importance, biggest upsets, most biased motions, Elo leaderboard |

## Future Work

- Add adjudicator panel composition as a feature
- Cluster motions by topic (econ, social policy, IR, etc.) using unsupervised methods
- Build a live mode for real-time predictions during tournaments
- Pull in data from other circuits (EUDC, WUDC, NSDA)
- Calibration analysis — do predicted probabilities match actual frequencies?

## About Me

**Jayesha Sharma** — Cornell University, Class of 2029, CS

- 3rd Place, World Individual Debating & Public Speaking Championships (Persuasive Speaking)
- Trained 100+ debaters as team co-captain
- Completed INFO 1998 (Cornell Data Science intro course)
- [GitHub](https://github.com/yourusername) · [LinkedIn](https://linkedin.com/in/yourprofile)

---

Built for my Cornell Data Science application.
