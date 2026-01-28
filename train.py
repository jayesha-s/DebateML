import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
import mlflow

from src.elo import compute_elo_ratings
from src.embeddings import embed_motions
from src.features import build_features, split_data
from src.model import train, evaluate, get_feature_importance, save_model

DATA_PATH = os.path.join("data", "WSDC Data - Sheet1.csv")
ELO_SAVE_PATH = os.path.join("models", "elo_ratings.json")
DATA_SAVE_PATH = os.path.join("models", "processed_data.joblib")


def main():
    print("=" * 60)
    print("DebateML Training Pipeline")
    print("=" * 60)

    # load data
    print("\n[1/6] Loading data...")
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: Data file not found at {DATA_PATH}")
        print("Place your WSDC CSV file in the data/ directory.")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    print(f"  Loaded {len(df)} debates from {df['Tournament'].nunique()} tournaments")

    df = df.dropna(subset=["Prop", "Opp", "Prop_Win", "Motion"])
    print(f"  {len(df)} debates after removing incomplete rows")

    # elo ratings
    print("\n[2/6] Computing Elo ratings...")
    df, elo_ratings = compute_elo_ratings(df)
    print(f"  Tracked {len(elo_ratings)} teams")
    top_teams = sorted(elo_ratings.items(), key=lambda x: x[1], reverse=True)[:5]
    print(f"  Top 5 by final Elo: {', '.join(f'{t} ({e:.0f})' for t, e in top_teams)}")

    os.makedirs("models", exist_ok=True)
    with open(ELO_SAVE_PATH, "w") as f:
        json.dump(elo_ratings, f, indent=2)

    # motion embeddings
    print("\n[3/6] Generating motion embeddings...")
    motions = df["Motion"].tolist()
    embeddings = embed_motions(motions)
    print(f"  Embedded {len(set(motions))} unique motions -> shape {embeddings.shape}")

    # features
    print("\n[4/6] Building features...")
    X, y, feature_names = build_features(df, embeddings)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"  Feature matrix: {X.shape}")
    print(f"  Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
    print(f"  Prop win rate: {y.mean():.3f}")

    # train with mlflow
    print("\n[5/6] Training model...")
    mlflow.set_experiment("DebateML")

    with mlflow.start_run(run_name="xgboost_debate_predictor"):
        params = {
            "n_estimators": 200,
            "max_depth": 4,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        }
        mlflow.log_params(params)
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.log_param("n_train", X_train.shape[0])
        mlflow.log_param("n_test", X_test.shape[0])

        model = train(X_train, y_train, params)
        metrics = evaluate(model, X_test, y_test)

        mlflow.log_metric("accuracy", metrics["accuracy"])
        mlflow.log_metric("auc", metrics["auc"])

        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  AUC:      {metrics['auc']:.4f}")

        importance = get_feature_importance(model, feature_names, top_k=10)
        print("\n  Top 10 features:")
        for name, imp in importance:
            print(f"    {name}: {imp:.4f}")

    # save everything
    print("\n[6/6] Saving artifacts...")
    save_model(model, feature_names)

    joblib.dump({
        "df": df,
        "embeddings": embeddings,
        "elo_ratings": elo_ratings,
        "feature_names": feature_names,
        "metrics": metrics,
    }, DATA_SAVE_PATH)

    print(f"\n  Model -> models/debate_model.joblib")
    print(f"  Data  -> models/processed_data.joblib")
    print(f"  Elo   -> models/elo_ratings.json")

    print("\n" + "=" * 60)
    print("Done! Run `streamlit run app.py` to launch the app.")
    print("=" * 60)


if __name__ == "__main__":
    main()
