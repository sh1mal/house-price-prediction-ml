# House Price Prediction ML

A machine learning project that predicts median house values using the California Housing dataset.

## Project Workflow

1. Load and inspect the dataset
2. Perform exploratory data analysis
3. Check missing values and duplicates
4. Analyze correlations and feature distributions
5. Split data into training and testing sets
6. Train a Linear Regression baseline
7. Train a Random Forest Regressor
8. Evaluate models using MAE, RMSE, and R²
9. Tune the Random Forest using cross-validation
10. Analyze feature importance
11. Save the trained model
12. Load the model for inference

## Models

### Linear Regression

- MAE: 0.533
- RMSE: 0.746
- R²: 0.576

### Random Forest

- MAE: 0.328
- RMSE: 0.506
- R²: 0.804

Random Forest performed significantly better than the Linear Regression baseline.

## Most Important Features

The Random Forest found Median Income to be the most important feature, followed by Average Occupancy and geographic location.

## Project Structure

```text
house-price-prediction-ml/
├── src/
│   ├── main.py
│   ├── eda.py
│   └── predict.py
├── models/
├── requirements.txt
├── README.md
└── .gitignore