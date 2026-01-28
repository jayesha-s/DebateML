import os
import json
import datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib

st.set_page_config(
    page_title="DebateML",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = os.path.join("models", "debate_model.joblib")
DATA_PATH = os.path.join("models", "processed_data.joblib")
LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "predictions.jsonl")


@st.cache_resource
def load_artifacts():
    if not os.path.exists(DATA_PATH):
        return None
    data = joblib.load(DATA_PATH)
    model = joblib.load(MODEL_PATH)
    return {"model": model, **data}


def log_prediction(payload):
    os.makedirs(LOG_DIR, exist_ok=True)
    payload["timestamp"] = datetime.datetime.now().isoformat()
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(payload) + "\n")


# check if model exists
artifacts = load_artifacts()

if artifacts is None:
    st.title("DebateML")
    st.warning(
        "No trained model found. Run the training pipeline first:\n\n"
        "```bash\npython train.py\n```\n\n"
        "This will compute Elo ratings, generate embeddings, "
        "train the classifier, and save everything."
    )
    st.stop()

model = artifacts["model"]
df = artifacts["df"]
embeddings = artifacts["embeddings"]
elo_ratings = artifacts["elo_ratings"]
feature_names = artifacts["feature_names"]
metrics = artifacts["metrics"]

# sidebar
st.sidebar.title("DebateML")
st.sidebar.markdown("Predicting competitive debate outcomes with ML")
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Debates:** {len(df)}")
st.sidebar.markdown(f"**Teams:** {len(elo_ratings)}")
st.sidebar.markdown(f"**Model Accuracy:** {metrics['accuracy']:.1%}")
st.sidebar.markdown(f"**Model AUC:** {metrics['auc']:.3f}")

# tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "Predict Outcome", "Motion Bias", "Team Explorer", "Insights"
])

# ---- Predict Outcome ----
with tab1:
    st.header("Predict Debate Outcome")
    st.markdown("Enter a motion and team Elo ratings to predict the result.")

    col1, col2 = st.columns([2, 1])
    with col1:
        motion_input = st.text_area(
            "Motion",
            placeholder="e.g., This House would ban private schools.",
            height=80,
        )
    with col2:
        prop_elo_input = st.number_input("Proposition Elo", value=1500, min_value=1000, max_value=2000, step=10)
        opp_elo_input = st.number_input("Opposition Elo", value=1500, min_value=1000, max_value=2000, step=10)

    if st.button("Predict", type="primary"):
        if not motion_input.strip():
            st.error("Please enter a motion.")
        else:
            from src.elo import expected_win_probability
            from src.embeddings import embed_motions, find_similar_motions

            elo_diff = prop_elo_input - opp_elo_input
            exp_win = expected_win_probability(prop_elo_input, opp_elo_input)
            motion_emb = embed_motions([motion_input], use_cache=False)

            elo_feats = [prop_elo_input, opp_elo_input, elo_diff, exp_win]
            eng_feats = [1, 0, len(motion_input.split()), 2025]
            feature_vec = np.array([elo_feats + eng_feats + motion_emb[0].tolist()])

            prob = model.predict_proba(feature_vec)[0][1]

            st.markdown("---")
            col_r1, col_r2, col_r3 = st.columns(3)
            col_r1.metric("Prop Win Probability", f"{prob:.1%}")
            col_r2.metric("Opp Win Probability", f"{1 - prob:.1%}")
            col_r3.metric("Elo Advantage", f"{elo_diff:+.0f} (Prop)")

            if prob > 0.55:
                st.success("Model favors **Proposition**.")
            elif prob < 0.45:
                st.success("Model favors **Opposition**.")
            else:
                st.info("The model considers this a **close debate**.")

            # show similar motions from training data
            st.subheader("Similar Motions from Training Data")
            similar = find_similar_motions(motion_input, df["Motion"].tolist(), embeddings, top_k=5)
            for motion_text, sim_score in similar:
                subset = df[df["Motion"] == motion_text]
                win_rate = subset["Prop_Win"].mean()
                st.markdown(
                    f"- **{motion_text}**  \n"
                    f"  Similarity: {sim_score:.3f} | Prop win rate: {win_rate:.0%} ({len(subset)} debates)"
                )

            log_prediction({
                "motion": motion_input,
                "prop_elo": prop_elo_input,
                "opp_elo": opp_elo_input,
                "predicted_prop_win_prob": round(float(prob), 4),
            })


# ---- Motion Bias ----
with tab2:
    st.header("Motion Bias Analysis")
    st.markdown(
        "Compare actual prop win rates against Elo-expected rates "
        "to see which motions are unfair."
    )

    from src.analysis import motion_bias_analysis
    bias_df = motion_bias_analysis(df)

    selected_motion = st.selectbox(
        "Select a motion to analyze",
        options=bias_df["motion"].tolist(),
        format_func=lambda x: x[:100] + "..." if len(x) > 100 else x,
    )

    row = bias_df[bias_df["motion"] == selected_motion].iloc[0]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Debates", row["total_debates"])
    col2.metric("Actual Prop Win Rate", f"{row['actual_prop_win_rate']:.1%}")
    col3.metric("Expected Prop Win Rate", f"{row['expected_prop_win_rate']:.1%}")
    col4.metric("Bias Score", f"{row['bias_score']:+.3f}")

    verdict_color = {"Prop-biased": "🔴", "Opp-biased": "🔵", "Balanced": "🟢"}
    st.markdown(f"### Verdict: {verdict_color.get(row['verdict'], '')} {row['verdict']}")

    if abs(row["bias_score"]) > 0.1:
        favored = "Proposition" if row["bias_score"] > 0 else "Opposition"
        st.markdown(
            f"This motion seems to favor **{favored}** beyond what team "
            f"strength alone would predict (bias = {row['bias_score']:+.3f})."
        )
    else:
        st.markdown("This motion looks **balanced** — outcomes match Elo expectations.")

    st.subheader("All Motions by Bias Score")
    fig = px.bar(
        bias_df.head(20),
        x="bias_score", y="motion", orientation="h",
        color="verdict",
        color_discrete_map={"Prop-biased": "#e74c3c", "Opp-biased": "#3498db", "Balanced": "#2ecc71"},
        labels={"bias_score": "Bias Score (Actual - Expected)", "motion": ""},
    )
    fig.update_layout(height=600, yaxis={"categoryorder": "total ascending"})
    fig.update_yaxes(ticktext=[m[:60] + "..." if len(m) > 60 else m for m in bias_df.head(20)["motion"]])
    st.plotly_chart(fig, use_container_width=True)


# ---- Team Explorer ----
with tab3:
    st.header("Team Explorer")

    from src.analysis import team_performance_summary
    from src.elo import get_team_elo_history

    all_teams = sorted(elo_ratings.keys())
    selected_team = st.selectbox("Select a team", options=all_teams)

    summary = team_performance_summary(df, selected_team)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Debates", summary["total_debates"])
    col2.metric("Wins", summary["wins"])
    col3.metric("Losses", summary["losses"])
    col4.metric("Win Rate", f"{summary['win_rate']:.0%}")
    col5.metric("Current Elo", f"{elo_ratings.get(selected_team, 1500):.0f}")

    st.markdown(f"**Peak Elo:** {summary['peak_elo']} | **Lowest Elo:** {summary['lowest_elo']}")
    st.markdown(
        f"**As Prop:** {summary['as_prop']['wins']}/{summary['as_prop']['debates']} wins | "
        f"**As Opp:** {summary['as_opp']['wins']}/{summary['as_opp']['debates']} wins"
    )

    # elo over time
    st.subheader("Elo Trajectory")
    history = get_team_elo_history(df)
    team_history = history.get(selected_team, [])

    if team_history:
        hist_df = pd.DataFrame(team_history)
        hist_df["debate_num"] = range(1, len(hist_df) + 1)
        hist_df["label"] = hist_df.apply(
            lambda r: f"vs {r['opponent']} ({r['result']})", axis=1
        )

        fig = go.Figure()
        colors = ["#2ecc71" if r == "Win" else "#e74c3c" for r in hist_df["result"]]
        fig.add_trace(go.Scatter(
            x=hist_df["debate_num"], y=hist_df["elo"],
            mode="lines+markers",
            marker=dict(color=colors, size=10),
            text=hist_df["label"],
            hovertemplate="%{text}<br>Elo: %{y:.0f}<extra></extra>",
            line=dict(color="#95a5a6"),
        ))
        fig.add_hline(y=1500, line_dash="dash", line_color="gray", annotation_text="Starting Elo (1500)")
        fig.update_layout(xaxis_title="Debate Number", yaxis_title="Elo Rating", height=400)
        st.plotly_chart(fig, use_container_width=True)

    # results by round
    st.subheader("Results by Round")
    if team_history:
        round_df = pd.DataFrame(team_history)
        round_summary = round_df.groupby("round").agg(
            wins=("result", lambda x: (x == "Win").sum()),
            total=("result", "count"),
        ).reset_index()
        round_summary["losses"] = round_summary["total"] - round_summary["wins"]

        fig2 = go.Figure()
        fig2.add_trace(go.Bar(name="Wins", x=round_summary["round"], y=round_summary["wins"], marker_color="#2ecc71"))
        fig2.add_trace(go.Bar(name="Losses", x=round_summary["round"], y=round_summary["losses"], marker_color="#e74c3c"))
        fig2.update_layout(barmode="stack", height=350, xaxis_title="Round", yaxis_title="Debates")
        st.plotly_chart(fig2, use_container_width=True)


# ---- Insights ----
with tab4:
    st.header("Model Insights")

    st.subheader("Feature Importance (Top 15)")
    from src.model import get_feature_importance
    importance = get_feature_importance(model, feature_names, top_k=15)
    imp_df = pd.DataFrame(importance, columns=["Feature", "Importance"])

    fig = px.bar(
        imp_df, x="Importance", y="Feature", orientation="h",
        color="Importance", color_continuous_scale="Viridis",
    )
    fig.update_layout(height=500, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Biggest Upsets")
    from src.analysis import find_upsets
    upsets_df = find_upsets(df, threshold=0.35)
    if not upsets_df.empty:
        display_cols = ["Tournament", "Round", "underdog", "favorite", "upset_magnitude", "Motion"]
        st.dataframe(
            upsets_df[display_cols].head(15).rename(columns={
                "underdog": "Underdog (Winner)",
                "favorite": "Favorite (Loser)",
                "upset_magnitude": "Upset Magnitude",
            }),
            use_container_width=True, hide_index=True,
        )
    else:
        st.info("No major upsets found with the current threshold.")

    st.subheader("Most Biased Motions")
    bias_top = bias_df.head(10)
    fig2 = px.bar(
        bias_top, x="bias_score", y="motion", color="verdict", orientation="h",
        color_discrete_map={"Prop-biased": "#e74c3c", "Opp-biased": "#3498db", "Balanced": "#2ecc71"},
    )
    fig2.update_layout(height=400, yaxis={"categoryorder": "total ascending"})
    fig2.update_yaxes(ticktext=[m[:50] + "..." if len(m) > 50 else m for m in bias_top["motion"]])
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Final Elo Leaderboard")
    leaderboard = sorted(elo_ratings.items(), key=lambda x: x[1], reverse=True)
    lb_df = pd.DataFrame(leaderboard, columns=["Team", "Elo"])
    lb_df["Elo"] = lb_df["Elo"].round(0).astype(int)
    lb_df.index = range(1, len(lb_df) + 1)
    lb_df.index.name = "Rank"
    st.dataframe(lb_df.head(25), use_container_width=True)

    st.subheader("Model Performance")
    col1, col2 = st.columns(2)
    col1.metric("Test Accuracy", f"{metrics['accuracy']:.1%}")
    col2.metric("Test AUC", f"{metrics['auc']:.3f}")
