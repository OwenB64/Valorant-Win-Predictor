import sqlite3
import pandas as pd

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Connect to database
conn = sqlite3.connect("data/valorant.sqlite")

# Load tables
games = pd.read_sql("SELECT * FROM Games;", conn)
scoreboard = pd.read_sql("SELECT * FROM Game_Scoreboard;", conn)

# Create team averages
team_stats = scoreboard.groupby(
    ["GameID", "TeamAbbreviation"]
).agg({
    "ACS": "mean",
    "Kills": "mean",
    "Deaths": "mean",
    "Assists": "mean",
    "ADR": "mean"
}).reset_index()

print("\nTEAM STATS:")
print(team_stats.head())

# Build dataset
rows = []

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

        "Team1_Win": int(
            game["Winner"] == game["Team1"]
        )
    })

model_data = pd.DataFrame(rows)

print("\nMODEL DATA:")
print(model_data.head())

# Clean missing values
print("\nMISSING VALUES:")
print(model_data.isna().sum())

model_data = model_data.dropna()

print("\nROWS AFTER CLEANING:")
print(len(model_data))

# Features and target
X = model_data.drop(["Team1_Win"], axis=1)
y = model_data["Team1_Win"]

print("\nFEATURES:")
print(X.head())

print("\nTARGET:")
print(y.head())

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTRAINING ROWS:")
print(len(X_train))

print("\nTEST ROWS:")
print(len(X_test))

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("\nMODEL ACCURACY:")
print(accuracy)

# Show feature importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.coef_[0]
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE:")
print(importance)