# DebateML

Predicting competitive debate outcomes using Elo ratings, sentence embeddings, and XGBoost. Built on ~540 WSDC debates from 2024–2025.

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

## How it works

- Compute Elo ratings for every team across all debates
- Embed motions using Sentence Transformers (all-MiniLM-L6-v2)
- Combine Elo features, round info, and embeddings into a feature matrix
- Train an XGBoost classifier, log metrics with MLflow
- Streamlit app for predictions and analysis

## Project structure

```
├── app.py             # dashboard
├── train.py           # training pipeline
├── src/
│   ├── elo.py         # elo system
│   ├── embeddings.py  # motion embeddings
│   ├── features.py    # feature engineering
│   ├── model.py       # xgboost wrapper
│   └── analysis.py    # bias/upset analysis
├── data/              # WSDC csv
├── models/            # saved artifacts
└── Dockerfile
```

## About

Built by Jayesha Sharma (Cornell '29, CS). I've been doing competitive debate for a while and wanted to see if the data actually backs up what debaters feel about motion fairness.
