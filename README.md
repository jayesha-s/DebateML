# DebateML

Predicting debate outcomes using Elo ratings, NLP embeddings, and XGBoost.

## Why I built this

I've been doing competitive debate for years — I placed 3rd at Worlds in Persuasive Speaking and I've coached over 100 debaters. One thing that always bugged me was how some motions just feel unfair. Like, certain topics clearly favor one side, but there's no real data to prove it. So I scraped 540+ debates from WSDC 2024 and 2025 and built a model to actually test it.

The idea is pretty simple: if I know how strong two teams are (Elo ratings) and what the motion is about (sentence embeddings), can I predict who wins? And more importantly, can I figure out which motions are biased by comparing the actual win rates to what Elo would predict?

## How it works

```
Motion text → Sentence Transformers (all-MiniLM-L6-v2) → 384-dim vector ─┐
                                                                           ├→ XGBoost → P(Prop wins)
Team names → Elo ratings (K=32, start at 1500) → elo diff, expected win ──┘
                + round number, elim flag, word count, year
```

The pipeline:
1. Process debates chronologically and compute Elo for every team
2. Embed each motion into a 384-dimensional vector
3. Stack all features together (Elo + engineered + embeddings)
4. Train XGBoost, log everything to MLflow
5. Serve predictions + analysis through a Streamlit dashboard

## Dataset

~540 debates from the World Schools Debating Championship (WSDC), 2024 and 2025. 60+ national teams, prelim rounds 1-8 plus elimination rounds through the Grand Final. Each row has the motion, both teams, the result, and the adjudicator panel.

## Results

*Fill in after running `python train.py`:*

- Prop win rate: ~X%
- Top teams by Elo: TBD
- Most biased motion: TBD
- Model accuracy: TBD
- AUC: TBD

## Setup

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

Or with Docker:
```bash
docker compose up --build
```

Then go to `http://localhost:8501`.

## Project structure

```
├── app.py              # streamlit dashboard
├── train.py            # training pipeline
├── src/
│   ├── elo.py          # elo rating system
│   ├── embeddings.py   # sentence transformer embeddings + caching
│   ├── features.py     # feature engineering
│   ├── model.py        # xgboost wrapper
│   └── analysis.py     # bias analysis, upsets, team stats
├── data/               # WSDC csv
├── models/             # saved model + processed data
├── logs/               # prediction logs (jsonl)
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/  # CI
```

## The app

Four tabs:
- **Predict Outcome** — type in a motion + Elo ratings, get a probability and similar motions
- **Motion Bias** — pick any motion, see if it's prop or opp biased
- **Team Explorer** — look up a team's Elo trajectory and win/loss record
- **Insights** — feature importance, biggest upsets, leaderboard

## What's next

- Use adjudicator panel info as features
- Cluster motions by topic
- Real-time predictions during a tournament
- More data from other circuits (EUDC, WUDC)

## About me

Jayesha Sharma, Cornell '29 CS. I competed at the World Individual Debating and Public Speaking Championships (3rd in Persuasive Speaking), co-captained my school's debate team, and took INFO 1998 (Cornell Data Science intro course). This is my project for the CDS application.
