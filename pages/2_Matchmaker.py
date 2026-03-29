import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances_argmin_min
import matplotlib.pyplot as plt
import os
import sys
import shap
from pathlib import Path

# Add the pages directory to the Python path
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.append(str(current_dir))

from fairness_metrics import evaluate_fairness
from shap_explainer import explain_matchmaking, plot_shap_summary, get_feature_impact_explanation, plot_feature_importance_bar

# -----------------------------
# Load models & dataset
# -----------------------------
@st.cache_data
def load_data():
    players = pd.read_csv("data/players.csv")
    ratings = pd.read_csv("data/player_ratings.csv")

    if 'trueskill_mu' in ratings.columns:
        players = pd.merge(players, ratings[['account_id','trueskill_mu']], on='account_id', how='left')
    else:
        players['trueskill_mu'] = np.random.uniform(20, 35, len(players))

    players.dropna(subset=['trueskill_mu'], inplace=True)
    for col in ['kills','deaths','assists']:
        if col not in players.columns:
            players[col] = 0
    return players

def load_models():
    with open("models/random_forest.pkl", "rb") as f:
        rf = pickle.load(f)
    with open("models/kmeans.pkl", "rb") as f:
        km = pickle.load(f)
    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return rf, km, scaler


# -----------------------------
# Utility functions
# -----------------------------
def find_opponents(player_df, players, features, scaler):
    X_scaled = scaler.transform(players[features])
    player_scaled = scaler.transform(player_df[features])
    distances = np.linalg.norm(X_scaled - player_scaled, axis=1)
    closest_idx = np.argsort(distances)[:3]
    return players.iloc[closest_idx]

def form_team(player_df, players, features, scaler, km_model, team_size=5):
    X_scaled = scaler.transform(players[features])
    player_scaled = scaler.transform(player_df[features])
    cluster_label = km_model.predict(player_scaled)[0]
    labels = km_model.predict(X_scaled)
    same_cluster_players = players[labels == cluster_label]
    if len(same_cluster_players) < team_size:
        return same_cluster_players
    return same_cluster_players.sample(n=team_size, random_state=42)


# -----------------------------
# Page UI
# -----------------------------
st.title("🤝 Player Matchmaker – Opponent & Team Formation")

players = load_data()
features = ['trueskill_mu','kills','deaths','assists']

if not os.path.exists("models/random_forest.pkl"):
    st.error("❌ Models not trained yet! Please go to 'Algorithm Comparison' page first.")
    st.stop()

rf, km, scaler = load_models()

account_id = st.text_input("Player ID / Account ID", "P001")
skill = st.number_input("Skill Rating (μ)", 0.0, 50.0, 25.0)
kills = st.number_input("Average Kills per Game", 0, 50, 5)
deaths = st.number_input("Average Deaths per Game", 0, 50, 3)
assists = st.number_input("Average Assists per Game", 0, 50, 7)
team_size = st.slider("Team Size", 1, 5, 5)

if st.button("🔍 Find Opponents & Form Team"):
    player_df = pd.DataFrame([[account_id, skill, kills, deaths, assists]],
                             columns=['account_id','trueskill_mu','kills','deaths','assists'])

    st.subheader("📊 Player Details")
    st.dataframe(player_df.style.hide(axis="index"))

    opponents = find_opponents(player_df, players, features, scaler)
    st.subheader("🎯 Top 3 Worthy Opponents")
    st.dataframe(opponents[['account_id','trueskill_mu','kills','deaths','assists']])

    team = form_team(player_df, players, features, scaler, km, team_size)
    st.subheader(f"🤝 Suggested Team (size={team_size})")
    st.dataframe(team[['account_id','trueskill_mu','kills','deaths','assists']])

    st.subheader("📈 Team Skill Distribution")
    fig, ax = plt.subplots()
    ax.bar(range(len(team)), team['trueskill_mu'])
    ax.set_xlabel("Player")
    ax.set_ylabel("Skill (μ)")
    st.pyplot(fig)

    # Calculate and display fairness metrics
    st.subheader("⚖️ Fairness Metrics")
    fairness_metrics = evaluate_fairness(player_df, team, opponents, players, features, scaler)
    
    # Statistical Parity
    st.write("**1. Statistical Parity**")
    col1, col2 = st.columns(2)
    col1.metric("Skill Parity Difference", f"{fairness_metrics['statistical_parity']['parity_difference']:.2f}")
    col2.metric("Skill Parity Ratio", f"{fairness_metrics['statistical_parity']['parity_ratio']:.2f}")
    st.caption("_Closer to 0 difference and 1.0 ratio indicates better statistical parity_")

    # Individual Fairness
    st.write("**2. Individual Fairness**")
    col1, col2, col3 = st.columns(3)
    col1.metric("Average Distance", f"{fairness_metrics['individual_fairness']['avg_distance']:.2f}")
    col2.metric("Min Distance", f"{fairness_metrics['individual_fairness']['min_distance']:.2f}")
    col3.metric("Max Distance", f"{fairness_metrics['individual_fairness']['max_distance']:.2f}")
    st.caption("_Lower distances indicate better individual fairness_")

    # Group Fairness
    st.write("**3. Group Fairness**")
    impact_ratios = fairness_metrics['group_fairness']['impact_ratios']
    col1, col2 = st.columns(2)
    col1.metric("Min Group Ratio", f"{fairness_metrics['group_fairness']['min_ratio']:.2f}")
    col2.metric("Max Group Ratio", f"{fairness_metrics['group_fairness']['max_ratio']:.2f}")
    
    # Show group representation
    st.write("Group Representation Ratios:")
    for group, ratio in impact_ratios.items():
        st.write(f"- {group.title()} skill group: {ratio:.2f}")
    st.caption("_Ratios closer to 1.0 indicate more balanced group representation_")

    # Add SHAP Analysis
    st.subheader("🔍 Decision Explanation (SHAP Analysis)")
    player_features = player_df[features].values
    shap_metrics = explain_matchmaking(rf, player_features, features)
    
    # Show feature importance
    st.write("**Feature Impact on Matchmaking:**")
    impact_explanations = get_feature_impact_explanation(shap_metrics)
    for explanation in impact_explanations:
        st.write(f"• {explanation}")
    
    # SHAP Feature Impact Visualization
    st.write("**SHAP Feature Impact Analysis:**")

    # Plot using precomputed SHAP-based contributions for robustness
    fig = plot_feature_importance_bar(shap_metrics['feature_contributions'])
    st.pyplot(fig)
    st.caption("_Longer bars indicate stronger impact on matchmaking decisions_")

    # Show numeric values
    st.write("Feature Importance Scores:")
    values = shap_metrics['feature_contributions'].items()
    sorted_values = sorted(values, key=lambda x: float(x[1]), reverse=True)
    for feature, value in sorted_values:
        st.write(f"• {feature}: {float(value):.3f}")
    
    # Overall Bias Assessment
    st.write("**Overall Bias Assessment:**")
    bias_level = shap_metrics['overall_bias']
    if bias_level < 0.1:
        bias_status = "✅ Low bias detected"
    elif bias_level < 0.2:
        bias_status = "⚠️ Moderate bias detected"
    else:
        bias_status = "❗ High bias detected"
    st.metric("Bias Level", f"{bias_level:.3f}", bias_status)
    st.caption("_Lower values indicate more fair and unbiased matchmaking_")

    # Overall Fairness Assessment (Good / Moderate / Poor)
    st.write("**Overall Fairness Assessment:**")
    parity_ratio = fairness_metrics['statistical_parity']['parity_ratio']
    group_min = fairness_metrics['group_fairness']['min_ratio']
    group_max = fairness_metrics['group_fairness']['max_ratio']
    group_dev = max(abs(group_min - 1.0), abs(group_max - 1.0))
    parity_dev = abs(parity_ratio - 1.0)

    if (bias_level < 0.1) and (parity_dev < 0.10) and (group_dev < 0.25):
        fairness_label = "✅ Good fairness"
        fairness_detail = "Balanced outcomes across players and groups"
        st.success(f"{fairness_label} — {fairness_detail}")
    else:
        fairness_label = "⚠️ Average fairness"
        fairness_detail = "Some disparities observed; potential for improvement"
        st.warning(f"{fairness_label} — {fairness_detail}")

else:
    st.info("Enter player details above and click **Find Opponents & Form Team**.")
