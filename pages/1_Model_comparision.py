import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, roc_curve, auc
)
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import os
import pickle
import warnings

warnings.filterwarnings("ignore")

# -----------------------------------
# Load dataset
# -----------------------------------
@st.cache_data
def load_data():
    players = pd.read_csv("data/players.csv")
    ratings = pd.read_csv("data/player_ratings.csv")

    # Merge trueskill_mu if present, else generate random values
    if 'trueskill_mu' in ratings.columns:
        players = pd.merge(players, ratings[['account_id', 'trueskill_mu']], on='account_id', how='left')
    else:
        players['trueskill_mu'] = np.random.uniform(20, 35, len(players))

    players.dropna(subset=['trueskill_mu'], inplace=True)

    # Fill missing performance columns
    for col in ['kills', 'deaths', 'assists']:
        if col not in players.columns:
            players[col] = 0
        players[col] = players[col].fillna(0)

    st.write(f"✅ Data Loaded: {players.shape[0]} players, {players.shape[1]} columns")
    return players


# -----------------------------------
# Feature preparation
# -----------------------------------
def prepare_features(df):
    features = ['trueskill_mu', 'kills', 'deaths', 'assists']
    X = df[features]
    return df, features


# -----------------------------------
# Train Models + Generate ROC + Clustering
# -----------------------------------
def train_models(X, y, rf_estimators=200, test_size=0.3, random_state=42):
    from sklearn.model_selection import train_test_split, cross_val_score

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state,
        stratify=y if len(np.unique(y)) > 1 else None
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # --- Random Forest ---
    rf = RandomForestClassifier(n_estimators=rf_estimators, random_state=random_state, n_jobs=-1)
    rf.fit(X_train_scaled, y_train)
    rf_test_acc = accuracy_score(y_test, rf.predict(X_test_scaled))
    rf_cv = cross_val_score(rf, scaler.transform(X), y, cv=5, scoring='accuracy')

    # --- Decision Tree ---
    dt = DecisionTreeClassifier(random_state=random_state)
    dt.fit(X_train_scaled, y_train)
    dt_test_acc = accuracy_score(y_test, dt.predict(X_test_scaled))
    dt_cv = cross_val_score(dt, scaler.transform(X), y, cv=5, scoring='accuracy')

    # --- ROC Curve ---
    rf_probs = rf.predict_proba(X_test_scaled)[:, 1]
    dt_probs = dt.predict_proba(X_test_scaled)[:, 1]
    rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_probs)
    dt_fpr, dt_tpr, _ = roc_curve(y_test, dt_probs)
    rf_auc = auc(rf_fpr, rf_tpr)
    dt_auc = auc(dt_fpr, dt_tpr)

    st.subheader("📊 ROC Curve Comparison")
    fig_roc, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rf_fpr, rf_tpr, label=f"Random Forest (AUC = {rf_auc:.2f})")
    ax.plot(dt_fpr, dt_tpr, label=f"Decision Tree (AUC = {dt_auc:.2f})")
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")
    st.pyplot(fig_roc)

    # --- KMeans Clustering ---
    km = KMeans(n_clusters=3, random_state=random_state, n_init=10)
    X_scaled = scaler.transform(X)
    km.fit(X_scaled)
    clusters = km.predict(X_scaled)

    st.subheader("🎯 KMeans Cluster Visualization")
    fig_cluster, ax2 = plt.subplots(figsize=(6, 5))
    scatter = ax2.scatter(X['kills'], X['assists'], c=clusters, cmap='viridis', s=50)
    ax2.set_xlabel("Kills")
    ax2.set_ylabel("Assists")
    ax2.set_title("Player Clusters (KMeans)")
    st.pyplot(fig_cluster)

    # --- Save models and scaler ---
    os.makedirs("models", exist_ok=True)
    with open("models/random_forest.pkl", "wb") as f:
        pickle.dump(rf, f)
    with open("models/decision_tree.pkl", "wb") as f:
        pickle.dump(dt, f)
    with open("models/kmeans.pkl", "wb") as f:
        pickle.dump(km, f)
    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    return rf_test_acc, dt_test_acc, rf_cv.mean(), dt_cv.mean()


# -----------------------------------
# Streamlit Page UI
# -----------------------------------
st.set_page_config(page_title="📊 Algorithm Comparison", layout="wide")
st.title("📊 Algorithm Comparison – Random Forest vs Decision Tree")

# Session state setup
if 'results_df' not in st.session_state:
    st.session_state.results_df = None
if 'model_winner' not in st.session_state:
    st.session_state.model_winner = None
if 'winner_score' not in st.session_state:
    st.session_state.winner_score = None

# --- Load and prepare data ---
players = load_data()
players, features = prepare_features(players)

# Define target (Above-median xp_per_min → 1 else 0)
if 'xp_per_min' in players.columns and not players['xp_per_min'].isna().all():
    y_target = (players['xp_per_min'] > players['xp_per_min'].median()).astype(int)
else:
    y_target = (players['trueskill_mu'] > players['trueskill_mu'].median()).astype(int)

# --- Train & Compare Button ---
if st.button("🚀 Train & Compare Models"):
    with st.spinner("Training models... please wait ⏳"):
        rf_test_acc, dt_test_acc, rf_cv_mean, dt_cv_mean = train_models(players[features], y_target)

    st.success("✅ Models trained and saved successfully!")

    # Store results
    st.session_state.results_df = pd.DataFrame({
        "Algorithm": ["Random Forest", "Decision Tree"],
        "Test Accuracy": [rf_test_acc, dt_test_acc],
        "CV Accuracy (5-fold mean)": [rf_cv_mean, dt_cv_mean]
    })

    # Determine winner
    if rf_cv_mean > dt_cv_mean:
        st.session_state.model_winner = "Random Forest"
        st.session_state.winner_score = rf_cv_mean
    else:
        st.session_state.model_winner = "Decision Tree"
        st.session_state.winner_score = dt_cv_mean

# --- Display results ---
if st.session_state.results_df is not None:
    st.subheader("📈 Accuracy Comparison (test set and 5-fold CV)")
    st.dataframe(st.session_state.results_df.style.format({
        "Test Accuracy": "{:.4f}",
        "CV Accuracy (5-fold mean)": "{:.4f}"
    }))
    st.bar_chart(st.session_state.results_df.set_index("Algorithm"))
    st.info(f"🏆 **{st.session_state.model_winner}** performed better by 5-fold CV mean accuracy ({st.session_state.winner_score:.4f}).")
else:
    st.info("Click **🚀 Train & Compare Models** to begin.")
