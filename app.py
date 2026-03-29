# import streamlit as st
# import pandas as pd
# import numpy as np
# import pickle
# import os
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.cluster import KMeans
# from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, silhouette_score
# import matplotlib.pyplot as plt
# import shap

# # ----------------------------------------------------------
# # 🔹 Load and aggregate data safely
# # ----------------------------------------------------------
# @st.cache_data
# def load_and_aggregate_data():
#     # Load tables
#     players = pd.read_csv("data/players.csv")
#     ratings = pd.read_csv("data/player_ratings.csv")
#     match_outcomes = pd.read_csv("data/match_outcomes.csv")

#     # Ensure correct column names
#     players_cols = players.columns.tolist()
#     ratings_cols = ratings.columns.tolist()
#     match_cols = match_outcomes.columns.tolist()

#     # Merge player skill (trueskill_mu) from ratings by account_id
#     if 'trueskill_mu' in ratings.columns:
#         players = pd.merge(players, ratings[['account_id','trueskill_mu']],
#                            on='account_id', how='left')
#     else:
#         st.warning("trueskill_mu not found in player_ratings.csv, assigning random skill")
#         players['trueskill_mu'] = np.random.uniform(20,35,len(players))

#     # Drop players without skill info
#     players = players.dropna(subset=['trueskill_mu'])

#     # Assign team
#     players['team'] = np.where(players['player_slot'] < 128, 'radiant', 'dire')

#     # Fill NaNs in stats
#     for col in ['kills','deaths','assists']:
#         if col in players.columns:
#             players[col] = players[col].fillna(0)
#         else:
#             players[col] = 0

#     # Aggregate team stats per match
#     team_stats = players.groupby(['match_id','team']).agg({
#         'kills':'sum',
#         'deaths':'sum',
#         'assists':'sum',
#         'trueskill_mu':'mean'
#     }).reset_index()

#     # Pivot radiant/dire teams
#     radiant = team_stats[team_stats['team']=='radiant'].set_index('match_id')
#     dire = team_stats[team_stats['team']=='dire'].set_index('match_id')

#     # Keep only matches that have both teams
#     common_matches = radiant.index.intersection(dire.index)
#     radiant = radiant.loc[common_matches]
#     dire = dire.loc[common_matches]

#     # Create aggregated df
#     df = pd.DataFrame()
#     df['radiant_kills'] = radiant['kills']
#     df['radiant_deaths'] = radiant['deaths']
#     df['radiant_assists'] = radiant['assists']
#     df['radiant_skill'] = radiant['trueskill_mu']

#     df['dire_kills'] = dire['kills']
#     df['dire_deaths'] = dire['deaths']
#     df['dire_assists'] = dire['assists']
#     df['dire_skill'] = dire['trueskill_mu']

#     # Merge match outcomes safely
#     if 'match_id' in match_outcomes.columns and 'radiant_win' in match_outcomes.columns:
#         match_outcomes = match_outcomes.set_index('match_id')
#         df = df.merge(match_outcomes[['radiant_win']], left_index=True, right_index=True, how='inner')
#     else:
#         df['radiant_win'] = np.random.choice([0,1], len(df))

#     # Compute skill difference & fair match label
#     df['skill_diff'] = abs(df['radiant_skill'] - df['dire_skill'])
#     df['fair_match'] = (df['skill_diff'] < 200).astype(int)

#     # Features and target
#     features = ['radiant_skill','dire_skill','skill_diff','radiant_kills','dire_kills']
#     X = df[features]
#     y = df['fair_match']

#     # Check for empty data before scaling
#     if len(X) == 0:
#         st.error("No data available after aggregation. Check your CSV files and column names.")
#         return df, X, y, np.array([])

#     # Scale features
#     scaler = StandardScaler()
#     X_scaled = scaler.fit_transform(X)

#     return df, X, y, X_scaled

# # ----------------------------------------------------------
# # 🔹 Train or load models
# # ----------------------------------------------------------
# def get_models(X_train, y_train, X_scaled):
#     os.makedirs("models", exist_ok=True)
#     rf_path = "models/random_forest.pkl"
#     km_path = "models/kmeans.pkl"

#     if os.path.exists(rf_path) and os.path.exists(km_path):
#         with open(rf_path, "rb") as f:
#             rf = pickle.load(f)
#         with open(km_path, "rb") as f:
#             km = pickle.load(f)
#         retrained = False
#     else:
#         rf = RandomForestClassifier(n_estimators=100, random_state=42)
#         rf.fit(X_train, y_train)

#         km = KMeans(n_clusters=2, random_state=42)
#         km.fit(X_scaled)

#         with open(rf_path, "wb") as f:
#             pickle.dump(rf, f)
#         with open(km_path, "wb") as f:
#             pickle.dump(km, f)
#         retrained = True

#     return rf, km, retrained

# # ----------------------------------------------------------
# # 🔹 Fairness metric
# # ----------------------------------------------------------
# def fairness_score(df):
#     if 'skill_diff' not in df.columns or len(df) == 0:
#         return 0
#     mean_diff = df.groupby('fair_match')['skill_diff'].mean()
#     if len(mean_diff) < 2:
#         return 0
#     fairness = 1 - (mean_diff[1] / (mean_diff[0] + mean_diff[1]))
#     return round(fairness, 3)

# # ----------------------------------------------------------
# # 🔹 SHAP explainability
# # ----------------------------------------------------------
# def explain_model(model, X_sample):
#     explainer = shap.TreeExplainer(model)
#     shap_values = explainer.shap_values(X_sample)
#     shap.summary_plot(shap_values[1], X_sample, show=False)
#     plt.tight_layout()
#     return plt

# # ----------------------------------------------------------
# # 🔹 Streamlit App
# # ----------------------------------------------------------
# st.set_page_config(page_title="🎮 Dota 2 Fair Matchmaker", layout="wide")
# st.title("🎮 Dota 2 Fair Matchmaking Tool")
# st.write("Random Forest predicts fair matches; K-Means clusters matches/players.")

# # Load and preprocess
# df, X, y, X_scaled = load_and_aggregate_data()

# if len(X) == 0:
#     st.stop()  # Stop app if no data

# st.subheader("Sample of Aggregated Match Data")
# st.dataframe(df.head())

# # Train/test split
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # Train/load models
# rf, km, retrained = get_models(X_train, y_train, X_scaled)
# st.write(f"Models {'retrained' if retrained else 'loaded from disk'} successfully.")

# # ---------------- Random Forest Evaluation ----------------
# st.header("⚙️ Random Forest: Predict Fair Matches")
# y_pred = rf.predict(X_test)
# acc = accuracy_score(y_test, y_pred)
# prec = precision_score(y_test, y_pred)
# rec = recall_score(y_test, y_pred)
# cm = confusion_matrix(y_test, y_pred)

# st.write(f"**Accuracy:** {acc:.2f}")
# st.write(f"**Precision:** {prec:.2f}")
# st.write(f"**Recall:** {rec:.2f}")
# st.write("**Confusion Matrix:**")
# st.write(cm)

# # Feature importance
# st.subheader("Feature Importance")
# fig, ax = plt.subplots()
# ax.barh(X.columns, rf.feature_importances_)
# ax.set_xlabel("Importance")
# ax.set_ylabel("Feature")
# st.pyplot(fig)

# # ---------------- K-Means Clustering ----------------
# st.header("🔹 K-Means: Match/Player Clustering")
# labels = km.predict(X_scaled)
# sil = silhouette_score(X_scaled, labels)
# st.write(f"**Silhouette Score:** {sil:.2f}")

# fig2, ax2 = plt.subplots()
# ax2.scatter(X_scaled[:,0], X_scaled[:,1], c=labels, cmap='viridis', s=20)
# ax2.set_title("K-Means Clusters (2D Projection)")
# st.pyplot(fig2)

# # ---------------- Fairness ----------------
# st.header("⚖️ Fairness Check")
# fair_val = fairness_score(df)
# st.metric("Fairness Score", fair_val)

# # ---------------- SHAP ----------------
# st.header("🧠 SHAP Explainability")
# st.write("SHAP summary for Random Forest predictions:")
# shap_fig = explain_model(rf, X_test.sample(min(100,len(X_test)), random_state=42))
# st.pyplot(shap_fig)

# st.success("✅ Models trained, evaluated, and visualized successfully.")























# import streamlit as st
# import pandas as pd
# import numpy as np
# import os
# import pickle
# from sklearn.preprocessing import StandardScaler
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.cluster import KMeans
# from sklearn.metrics import accuracy_score
# import matplotlib.pyplot as plt

# # -----------------------------
# # Load Data
# # -----------------------------
# @st.cache_data
# def load_data():
#     players = pd.read_csv("data/players.csv")
#     ratings = pd.read_csv("data/player_ratings.csv")

#     if 'trueskill_mu' in ratings.columns:
#         players = pd.merge(players, ratings[['account_id', 'trueskill_mu']], on='account_id', how='left')
#     else:
#         players['trueskill_mu'] = np.random.uniform(20, 35, len(players))

#     players.dropna(subset=['trueskill_mu'], inplace=True)
#     return players


# # -----------------------------
# # Prepare Features
# # -----------------------------
# def prepare_features(df):
#     for col in ['kills', 'deaths', 'assists']:
#         if col not in df.columns:
#             df[col] = 0
#         df[col] = df[col].fillna(0)

#     features = ['trueskill_mu', 'kills', 'deaths', 'assists']
#     df = df.reset_index(drop=True)
#     return df, features


# # -----------------------------
# # Train Models & Compare
# # -----------------------------
# def train_models(X, y):
#     scaler = StandardScaler()
#     X_scaled = scaler.fit_transform(X)

#     # Train Random Forest
#     rf = RandomForestClassifier(n_estimators=200, random_state=42)
#     rf.fit(X_scaled, y)
#     rf_pred = rf.predict(X_scaled)
#     rf_acc = accuracy_score(y, rf_pred)

#     # Train Decision Tree
#     dt = DecisionTreeClassifier(random_state=42)
#     dt.fit(X_scaled, y)
#     dt_pred = dt.predict(X_scaled)
#     dt_acc = accuracy_score(y, dt_pred)

#     # Cluster for team formation
#     km = KMeans(n_clusters=3, random_state=42)
#     km.fit(X_scaled)

#     return rf, dt, km, scaler, rf_acc, dt_acc


# # -----------------------------
# # Find 3 Closest Opponents
# # -----------------------------
# def find_opponents(player_df, players, features, scaler):
#     X_scaled = scaler.transform(players[features])
#     player_scaled = scaler.transform(player_df[features])
#     distances = np.linalg.norm(X_scaled - player_scaled, axis=1)
#     closest_indices = np.argsort(distances)[:3]
#     return players.iloc[closest_indices]


# # -----------------------------
# # Form Balanced Team
# # -----------------------------
# def form_team(player_df, players, features, scaler, km_model, team_size=5):
#     X_scaled = scaler.transform(players[features])
#     player_scaled = scaler.transform(player_df[features])
#     player_cluster = km_model.predict(player_scaled)[0]
#     labels = km_model.predict(X_scaled)
#     same_cluster_players = players[labels == player_cluster]

#     if len(same_cluster_players) < team_size:
#         team = same_cluster_players
#     else:
#         team = same_cluster_players.sample(n=team_size, random_state=42)

#     return team


# # -----------------------------
# # Streamlit App
# # -----------------------------
# st.set_page_config(page_title="🎮 Fair MatchMaker ML Comparison", layout="wide")

# st.title("🎯 AI-Based Matchmaking System with Algorithm Comparison")

# players = load_data()
# players, features = prepare_features(players)
# y_dummy = np.random.choice([0, 1], size=len(players))  # simulated target

# st.sidebar.header("Player Input")
# account_id = st.sidebar.text_input("Player ID", "P001")
# skill = st.sidebar.number_input("Skill Rating (μ)", 0.0, 50.0, 25.0)
# kills = st.sidebar.number_input("Kills per Game", 0, 50, 5)
# deaths = st.sidebar.number_input("Deaths per Game", 0, 50, 3)
# assists = st.sidebar.number_input("Assists per Game", 0, 50, 7)
# team_size = st.sidebar.slider("Team Size", 1, 5, 5)

# if st.sidebar.button("🚀 Run ML Comparison"):
#     rf, dt, km, scaler, rf_acc, dt_acc = train_models(players[features], y_dummy)

#     player_df = pd.DataFrame([[account_id, skill, kills, deaths, assists]],
#                              columns=['account_id', 'trueskill_mu', 'kills', 'deaths', 'assists'])
#     player_df = player_df.reset_index(drop=True)

#     st.subheader("📊 Player Details")
#     st.dataframe(player_df.style.hide(axis="index"))

#     st.subheader("📈 Model Accuracy Comparison")
#     acc_df = pd.DataFrame({
#         "Algorithm": ["Random Forest", "Decision Tree"],
#         "Accuracy": [rf_acc, dt_acc]
#     })
#     st.dataframe(acc_df)
#     st.bar_chart(acc_df.set_index("Algorithm"))

#     # Opponents
#     opponents = find_opponents(player_df, players, features, scaler)
#     st.subheader("🎯 Top 3 Worthy Opponents")
#     st.dataframe(opponents[['account_id', 'trueskill_mu', 'kills', 'deaths', 'assists']])

#     # Team
#     team = form_team(player_df, players, features, scaler, km, team_size)
#     st.subheader(f"🤝 Suggested Team (size={team_size})")
#     st.dataframe(team[['account_id', 'trueskill_mu', 'kills', 'deaths', 'assists']])

#     # Visualization
#     st.subheader("📊 Team Skill Distribution")
#     fig, ax = plt.subplots()
#     ax.bar(range(len(team)), team['trueskill_mu'])
#     ax.set_xlabel("Player")
#     ax.set_ylabel("Skill (μ)")
#     st.pyplot(fig)
# else:
#     st.info("👈 Enter details and click 'Run ML Comparison' to train and compare models.")


































import streamlit as st

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="🎮 Fair MatchMaker ML System",
    page_icon="🎯",
    layout="wide"
)

# -----------------------------
# Main Title
# -----------------------------
st.title("🎯 Fair MatchMaker ML System")

# -----------------------------
# Functionality Overview
# -----------------------------
st.header("🔹 What This Website Does")

st.markdown("""
This platform is designed to create **fair and balanced online game matches** using **Machine Learning**.  
It has **two main functionalities**:
""")

# -----------------------------
# Functionality: Algorithm Comparison
# -----------------------------
st.subheader("1️⃣ Algorithm Comparison")
st.markdown("""
- Compares **Random Forest (RF)** and **Decision Tree (DT)** classifiers to see which one predicts a chosen target better.
- **Why we use RF and DT:**  
  - Both are standard supervised classifiers.  
  - They allow **accuracy and cross-validation (CV) comparison**.  
  - Helps understand which algorithm fits the dataset better.  
- **Metrics provided:**  
  - **Test Accuracy:** Performance on unseen data.  
  - **5-Fold CV Accuracy:** Robust estimate of generalization.  
- ⚠️ Note: This step is for **algorithm evaluation** only, not for forming teams.
""")

# -----------------------------
# Functionality: Matchmaker
# -----------------------------
st.subheader("2️⃣ Matchmaker")
st.markdown("""
- Forms **balanced teams** and suggests **worthy opponents** for a given player.
- Uses **K-Means clustering** to group players with similar features:
  - **Skill rating**
  - **Kills**
  - **Deaths**
  - **Assists**
- **How it works:**
  1. Input a player’s statistics.
  2. Compute distances to other players.
  3. Suggest **top 3 closest opponents**.
  4. Form a **balanced team** from the cluster of players.
- **Metrics / Visualizations:**  
  - **Team skill distribution chart** to visualize balance.  
  - **Cluster cohesion** can indicate how well the team members fit together.
""")



# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:gray;'>🎓 Fair MatchMaker ML System | Developed for Demonstration |  2025</div>",
    unsafe_allow_html=True
)
