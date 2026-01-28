import pandas as pd
import numpy as np

DEFAULT_ELO = 1500
K_FACTOR = 32

# maps round names to numbers so we can sort debates chronologically
ROUND_ORDER = {
    "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
    "Double-Octofinals": 9, "Octofinals": 10, "Quarterfinals": 11,
    "Semifinals": 12, "Finals": 13, "Grand Final": 13,
}


def _round_sort_key(round_name):
    return ROUND_ORDER.get(round_name.strip(), 99)


def expected_win_probability(elo_a, elo_b):
    """E_A = 1 / (1 + 10^((R_B - R_A) / 400))"""
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def update_elo(old_elo, expected, actual, k=K_FACTOR):
    return old_elo + k * (actual - expected)


def compute_elo_ratings(df):
    """Goes through every debate in order and updates team Elos.
    Returns the df with new columns + a dict of final ratings."""
    df = df.copy()

    # sort by year then round
    df["_round_order"] = df["Round"].apply(_round_sort_key)
    df["_year"] = df["Tournament"].str.extract(r"(\d{4})").astype(float)
    df = df.sort_values(["_year", "_round_order"]).reset_index(drop=True)

    elo_ratings = {}
    prop_elos, opp_elos, elo_diffs, prop_expected = [], [], [], []

    for _, row in df.iterrows():
        prop_team = row["Prop"].strip()
        opp_team = row["Opp"].strip()
        result = row["Prop_Win"]

        # default 1500 if we haven't seen the team before
        prop_elo = elo_ratings.get(prop_team, DEFAULT_ELO)
        opp_elo = elo_ratings.get(opp_team, DEFAULT_ELO)

        exp_prop = expected_win_probability(prop_elo, opp_elo)

        prop_elos.append(prop_elo)
        opp_elos.append(opp_elo)
        elo_diffs.append(prop_elo - opp_elo)
        prop_expected.append(exp_prop)

        # update after the debate
        if pd.notna(result):
            actual_prop = float(result)
            elo_ratings[prop_team] = update_elo(prop_elo, exp_prop, actual_prop)
            elo_ratings[opp_team] = update_elo(opp_elo, 1.0 - exp_prop, 1.0 - actual_prop)

    df["prop_elo"] = prop_elos
    df["opp_elo"] = opp_elos
    df["elo_diff"] = elo_diffs
    df["prop_expected_win"] = prop_expected

    df = df.drop(columns=["_round_order", "_year"])

    return df, elo_ratings


def get_team_elo_history(df):
    """Builds a dict of team -> list of debate entries for trajectory plotting."""
    history = {}

    for _, row in df.iterrows():
        prop = row["Prop"].strip()
        opp = row["Opp"].strip()

        if prop not in history:
            history[prop] = []
        if opp not in history:
            history[opp] = []

        history[prop].append({
            "round": row["Round"],
            "tournament": row["Tournament"],
            "elo": row["prop_elo"],
            "opponent": opp,
            "result": "Win" if row["Prop_Win"] == 1 else "Loss",
            "side": "Prop",
        })
        history[opp].append({
            "round": row["Round"],
            "tournament": row["Tournament"],
            "elo": row["opp_elo"],
            "opponent": prop,
            "result": "Loss" if row["Prop_Win"] == 1 else "Win",
            "side": "Opp",
        })

    return history
