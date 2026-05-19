import sqlite3
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

conn = sqlite3.connect("data/valorant.sqlite")

# load games table
games = pd.read_sql("SELECT * FROM Games;", conn)

# load player stats
scoreboard = pd.read_sql("SELECT * FROM Game_Scoreboard;", conn)

print(games.head())
print(scoreboard.head())

# group player data by GameID and TeamAbb
team_stats = scoreboard.groupby(["GameID", "TeamAbbreviation"]).agg(
    {
        "ACS": "mean",
        "Kills": "mean",
        "Deaths": "mean",
        "Assists": "mean",
        "ADR": "mean",
    }
).reset_index()

print(team_stats.head())

# seperate teams
team1_stats = team_stats.iloc[::2].reset_index(drop=True)
team2_stats = team_stats.iloc[1::2].reset_index(drop=True)

print("\nTEAM 1 STATS:")
print(team1_stats.head())

print("\nTEAM 2 STATS:")
print(team2_stats.head())


# new DataFrame containing stats for both teams in each game.

model_data = pd.DataFrame()

# Add GameID
model_data["GameID"] = team1_stats["GameID"]

# Team 1 statistics
model_data["Team1_ACS"] = team1_stats["ACS"]
model_data["Team1_Kills"] = team1_stats["Kills"]
model_data["Team1_Deaths"] = team1_stats["Deaths"]
model_data["Team1_Assists"] = team1_stats["Assists"]
model_data["Team1_ADR"] = team1_stats["ADR"]

# Team 2 statistics
model_data["Team2_ACS"] = team2_stats["ACS"]
model_data["Team2_Kills"] = team2_stats["Kills"]
model_data["Team2_Deaths"] = team2_stats["Deaths"]
model_data["Team2_Assists"] = team2_stats["Assists"]
model_data["Team2_ADR"] = team2_stats["ADR"]

print("\nMODEL DATA:")
print(model_data.head())

# Create target
# 1 = Team1 won, 0 = Team2 won
games["Team1_Win"] = (
    games["Winner"] == games["Team1"]
).astype(int)

# Add target column to model_data
model_data["Team1_Win"] = games["Team1_Win"]

print("\nFINAL DATA:")
print(model_data.head())

# Remove rows with missing values.
model_data = model_data.dropna()

print("\nROWS AFTER CLEANING:")
print(len(model_data))

# drop GameID and Team1_Win
X = model_data.drop(["GameID", "Team1_Win"], axis=1)

y = model_data["Team1_Win"]

print("\nFEATURES:")
print(X.head())

print("\nTARGET:")
print(y.head())

# split data for training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nTRAINING ROWS:")
print(len(X_train))

print("\nTEST ROWS:")
print(len(X_test))

# create LR model
model = LogisticRegression(max_iter=1000)

# train model
model.fit(X_train, y_train)

# predict winners
predictions = model.predict(X_test)

# accuarcy
accuracy = accuracy_score(y_test, predictions)

print("\nMODEL ACCURACY:")
print(accuracy)