import sqlite3
import pandas as pd
import os
print(os.getcwd())

# connect python to database file
conn = sqlite3.connect("data/valorant.sqlite")

# what tables exist in this database?
query = """
Select name
From sqlite_master
Where type = 'table';
"""

# runs sql query and saves results as a DataFrame
tables = pd.read_sql(query, conn)

# print table names
print(tables)

# Go through each tabl one at a time
for table in tables["name"]:
    print("\n" + "=" * 50)
    print(f"table: {table}")
    print("=" * 50)

    # what data exist
    columns = pd.read_sql(f"PRAGMA table_info({table});", conn)
    print("\nCOLUMNS:")
    print(columns[["name", "type"]])

    # Show first five rows from table, limit 5 means
    sample = pd.read_sql(f"SELECT * FROM {table} LIMIT 5;", conn)

    print("\nFIRST 5 ROWS:")
    print(sample)

# load full games table
games = pd.read_sql("SELECT * FROM Games;", conn)

# first five rows of games table
print("\nGAMES TABLE:")
print(games.head())

# display info
print("\nDATAFRAME INFO:")
print(games.info())

# target
# 1 = Team1 Win, 0 = Team2 Win
games["Team1_Win"] = (games["Winner"] == games["Team1"]).astype(int)

# show new column
print("\n TARGET VARIABLE:")
print(games[["Team1", "Team2", "Winner", "Team1_Win"]].head())


# select the columns we want to use as INPUTS for model
features = games[
    [ 
    "Map",

    "Team1_TotalRounds",
    "Team2_TotalRounds",

    "Team1_PistolWon",
    "Team2_PistolWon",

    "Team1_EcoWon",
    "Team2_EcoWon",

    "Team1_SemiBuyWon",
    "Team2_SemiBuyWon",

    "Team1_FullBuyWon",
    "Team2_FullBuyWon"
    ]
]

# what I want to predict
target = games["Team1_Win"]

# show first five rows of features
print("\nFEATURES:")
print(features.head())

# show first five target values
print("\nTARGET:")
print(target.head())

################################################################################
# Convert maps to numerical form
# One-Hot
features = pd.get_dummies(features, columns=["Map"])

# show updateed
print("\nENCODED FEATURES:")
print(features.head())
################################################################################