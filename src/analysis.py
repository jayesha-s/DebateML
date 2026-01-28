import pandas as pd
import numpy as np

DEFAULT_ELO = 1500


def motion_bias_analysis(df):
    """Compares actual prop win rate vs elo-expected to find biased motions."""
    results = []
    for motion, group in df.groupby("Motion"):
        n = len(group)
        actual = group["Prop_Win"].mean()
        expected = group["prop_expected_win"].mean()
        bias = actual - expected

        if bias > 0.1:
            verdict = "Prop-biased"
        elif bias < -0.1:
            verdict = "Opp-biased"
        else:
            verdict = "Balanced"

        results.append({
            "motion": motion,
            "total_debates": n,
            "actual_prop_win_rate": round(actual, 3),
            "expected_prop_win_rate": round(expected, 3),
            "bias_score": round(bias, 3),
            "verdict": verdict,
        })

    return pd.DataFrame(results).sort_values("bias_score", key=abs, ascending=False)


def find_upsets(df, threshold=0.3):
    """Finds debates where the underdog won (low expected win prob)."""
    upsets = []
    for _, row in df.iterrows():
        prop_exp = row["prop_expected_win"]
        prop_won = row["Prop_Win"]

        if prop_exp < threshold and prop_won == 1:
            upsets.append({
                **row.to_dict(),
                "underdog": row["Prop"],
                "favorite": row["Opp"],
                "upset_magnitude": round(1.0 - prop_exp, 3),
            })
        elif prop_exp > (1.0 - threshold) and prop_won == 0:
            upsets.append({
                **row.to_dict(),
                "underdog": row["Opp"],
                "favorite": row["Prop"],
                "upset_magnitude": round(prop_exp, 3),
            })

    result = pd.DataFrame(upsets)
    if not result.empty:
        result = result.sort_values("upset_magnitude", ascending=False)
    return result


def team_performance_summary(df, team):
    """Gets overall stats for a team across all their debates."""
    as_prop = df[df["Prop"].str.strip() == team]
    as_opp = df[df["Opp"].str.strip() == team]

    prop_wins = int(as_prop["Prop_Win"].sum())
    opp_wins = int((1 - as_opp["Prop_Win"]).sum())
    total = len(as_prop) + len(as_opp)
    wins = prop_wins + opp_wins
    losses = total - wins

    all_elos = list(as_prop["prop_elo"]) + list(as_opp["opp_elo"])

    return {
        "team": team,
        "total_debates": total,
        "wins": wins,
        "losses": losses,
        "win_rate": round(wins / total, 3) if total > 0 else 0.0,
        "peak_elo": round(max(all_elos), 1) if all_elos else DEFAULT_ELO,
        "lowest_elo": round(min(all_elos), 1) if all_elos else DEFAULT_ELO,
        "as_prop": {"debates": len(as_prop), "wins": prop_wins},
        "as_opp": {"debates": len(as_opp), "wins": opp_wins},
    }


def year_over_year_comparison(df):
    """Compares how teams did across different tournament years."""
    df = df.copy()
    df["year"] = df["Tournament"].str.extract(r"(\d{4})").astype(int)

    records = []
    for (team_col, win_calc) in [("Prop", lambda r: r["Prop_Win"]), ("Opp", lambda r: 1 - r["Prop_Win"])]:
        for (year, team), group in df.groupby(["year", team_col]):
            team_name = team.strip()
            wins = sum(win_calc(row) for _, row in group.iterrows())
            total = len(group)

            elo_col = "prop_elo" if team_col == "Prop" else "opp_elo"
            final_elo = group[elo_col].iloc[-1]

            records.append({
                "team": team_name,
                "year": year,
                "wins": int(wins),
                "total_debates": total,
                "win_rate": round(wins / total, 3) if total > 0 else 0.0,
                "final_elo": round(final_elo, 1),
            })

    result = pd.DataFrame(records)
    result = result.groupby(["team", "year"]).agg({
        "wins": "sum",
        "total_debates": "sum",
        "final_elo": "max",
    }).reset_index()
    result["win_rate"] = (result["wins"] / result["total_debates"]).round(3)

    return result.sort_values(["team", "year"])
