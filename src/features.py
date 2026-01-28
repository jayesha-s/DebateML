import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

ELIM_ROUNDS = {
    "Double-Octofinals", "Octofinals", "Quarterfinals",
    "Semifinals", "Finals", "Grand Final",
}


def _extract_round_number(round_name):
    cleaned = round_name.strip()
    try:
        return int(cleaned)
    except ValueError:
        mapping = {
            "Double-Octofinals": 9, "Octofinals": 10,
            "Quarterfinals": 11, "Semifinals": 12,
            "Finals": 13, "Grand Final": 13,
        }
        return mapping.get(cleaned, 0)


def _extract_year(tournament):
    match = re.search(r"(\d{4})", tournament)
    return int(match.group(1)) if match else 0


def build_features(df, embeddings):
    """Combines elo features, motion embeddings, and some hand-crafted
    features into one big feature matrix. Returns X, y, feature_names."""
    df = df.copy()

    elo_features = df[["prop_elo", "opp_elo", "elo_diff", "prop_expected_win"]].values

    # extra features I thought might be useful
    round_numbers = df["Round"].apply(_extract_round_number).values.reshape(-1, 1)
    is_elim = df["Round"].apply(lambda r: 1 if r.strip() in ELIM_ROUNDS else 0).values.reshape(-1, 1)
    motion_word_count = df["Motion"].apply(lambda m: len(str(m).split())).values.reshape(-1, 1)
    tournament_year = df["Tournament"].apply(_extract_year).values.reshape(-1, 1)

    engineered = np.hstack([round_numbers, is_elim, motion_word_count, tournament_year])

    X = np.hstack([elo_features, engineered, embeddings])
    y = df["Prop_Win"].values.astype(int)

    elo_names = ["prop_elo", "opp_elo", "elo_diff", "prop_expected_win"]
    eng_names = ["round_number", "is_elimination", "motion_word_count", "tournament_year"]
    emb_names = [f"emb_{i}" for i in range(embeddings.shape[1])]
    feature_names = elo_names + eng_names + emb_names

    return X, y, feature_names


def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
