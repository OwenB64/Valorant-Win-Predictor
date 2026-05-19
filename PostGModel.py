# Post game stat model

import sqlite3
import pandas as pd

# seperate data
from sklearn.model_selection import train_test_split

# LR
from sklearn.linear_model import LogisticRegression

# % of predictions correct 
from sklearn.metrics import accuracy_score

conn = sqlite3.connect("data/valorant.sqlite")

# load table
games = pd.read_sql("SELECT * FROM Games;", conn)

# target
games["Team1_Win"] = (games["Winner"] == games["Team1"]).astype(int)

features = games[
    [ 
    "Map",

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

target = games["Team1_Win"]

# convert map
features = pd.get_dummies(features, columns=["Map"])

# check missing values
print("\nMISSING VALUES BEFORE CLEANING:")
print(features.isna().sum())

# Remove rows that contain missing feature values
model_data = features.copy()
model_data["Team1_Win"] = target
model_data = model_data.dropna()    # drop rows

# seperate cleaned data
features = model_data.drop("Team1_Win", axis=1)
target = model_data["Team1_Win"]
print("\nROWS AFTER REMOVING MISSING VALUES:")
print(len(model_data))

# split data
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)

# create model
model = LogisticRegression(max_iter=1000)

# train model
model.fit(X_train,y_train)

# prediction with tmodel
predictions = model.predict(X_test)

# Compare to real answers
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:")
print(accuracy)