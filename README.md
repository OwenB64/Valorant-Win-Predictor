# Valorant Match Prediction

This project uses machine learning to predict the winner of professional Valorant matches using player and team statistics.

## What This Project Does

- Connects to a SQLite database containing Valorant match data
- Cleans and processes team statistics using pandas
- Uses Logistic Regression to predict match winners
- Visualizes feature importance using matplotlib

## Technologies Used

- Python
- SQLite
- pandas
- scikit-learn
- matplotlib

## Dataset

The dataset contains professional Valorant match data from around 2021–2022, including:

- Match results
- Team statistics
- Player statistics
- ACS
- ADR
- Kills and deaths

## Model Accuracy

Final Logistic Regression model accuracy:

76.7%

# Most Important Features

The model found these statistics had the biggest impact on predicting wins:

- Kills
- Deaths
- ADR
- ACS

# Files

- EData.py: Explored SQL tables and inspect files
- PreGModel.py: Inital prediction model using post game statistics
- feature_importance.py: Analyzed the importance of features
- visualize.py: Created a graph to view importance

# Future Improvements

- Use updated Valorant datasets and current VCT teams
- Add map-specific predictions
- Compare Logistic Regression with Random Forest models
- Create live match prediction tools

# What I Practiced

- Working with SQL databases in Python
- Cleaning and processing real-world datasets
- Using pandas for data analysis
- Building machine learning workflows
- Training Logistic Regression models
- Visualizing data using matplotlib
- Debugging missing values and data leakage
- Analyzing feature importance in machine learning models
