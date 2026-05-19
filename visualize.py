import sqlite3
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Connect to database
conn = sqlite3.connect("data/valorant.sqlite")

# Load tables
games = pd.read_sql("SELECT * FROM Games;", conn)
scoreboard = pd.read_sql(
    "SELECT * FROM Game_Scoreboard;",
    conn
)

# Create average team stats
team_stats = scoreboard.groupby(
    ["GameID", "TeamAbbreviation"]
).agg({
    "ACS": "mean",
    "Kills": "mean",
    "Deaths": "mean",
    "Assists": "mean",
    "ADR": "mean"
}).reset_index()

rows = []

# Build dataset for model
for _, game in games.iterrows():

    game_teams = team_stats[
        team_stats["GameID"] == game["GameID"]
    ]

    if len(game_teams) != 2:
        continue

    team_a = game_teams.iloc[0]
    team_b = game_teams.iloc[1]

    rows.append({
        "Team1_ACS": team_a["ACS"],
        "Team1_Kills": team_a["Kills"],
        "Team1_Deaths": team_a["Deaths"],
        "Team1_Assists": team_a["Assists"],
        "Team1_ADR": team_a["ADR"],

        "Team2_ACS": team_b["ACS"],
        "Team2_Kills": team_b["Kills"],
        "Team2_Deaths": team_b["Deaths"],
        "Team2_Assists": team_b["Assists"],
        "Team2_ADR": team_b["ADR"],

        # 1 = Team1 wins
        # 0 = Team2 wins
        "Team1_Win": int(
            game["Winner"] == game["Team1"]
        )
    })

# Create DataFrame
model_data = pd.DataFrame(rows)

# Remove missing values
model_data = model_data.dropna()

# Features and target
X = model_data.drop(["Team1_Win"], axis=1)
y = model_data["Team1_Win"]

# Split training/testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Get feature importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.coef_[0]
})

importance = importance.sort_values(
    by="Importance"
)

# Create graph
plt.figure(figsize=(10, 6))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Valorant Match Prediction Feature Importance")

plt.tight_layout()

# Show graph
plt.savefig("feature_importance_graph.png")
plt.show()
