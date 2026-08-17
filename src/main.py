import os
import joblib
import numpy as np
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -----------------------------
# SETTINGS
# -----------------------------

RUN_TUNING = False


# -----------------------------
# HELPER FUNCTION
# -----------------------------

def evaluate_model(name, y_test, predictions):
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print(f"\n{name}")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)


# -----------------------------
# LOAD DATA
# -----------------------------

housing = fetch_california_housing(as_frame=True)
df = housing.frame

X = df.drop(columns=["MedHouseVal"])
y = df["MedHouseVal"]


# -----------------------------
# TRAIN / TEST SPLIT
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -----------------------------
# LINEAR REGRESSION BASELINE
# -----------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

linear_model = LinearRegression()
linear_model.fit(X_train_scaled, y_train)

linear_predictions = linear_model.predict(X_test_scaled)

evaluate_model(
    "Linear Regression",
    y_test,
    linear_predictions
)


# -----------------------------
# RANDOM FOREST
# -----------------------------

if RUN_TUNING:

    params = {
        "max_depth": [10, 15, 20, None]
    }

    search = GridSearchCV(
        RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),
        params,
        cv=5,
        scoring="r2",
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    print("\nBest parameters:", search.best_params_)
    print("Best validation R2:", search.best_score_)

else:

    best_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )

    best_model.fit(X_train, y_train)


# -----------------------------
# FINAL EVALUATION
# -----------------------------

final_predictions = best_model.predict(X_test)

evaluate_model(
    "Random Forest",
    y_test,
    final_predictions
)

print(
    "\nRandom Forest Train R2:",
    best_model.score(X_train, y_train)
)

print(
    "Random Forest Test R2:",
    best_model.score(X_test, y_test)
)


# -----------------------------
# FEATURE IMPORTANCE
# -----------------------------

importance = pd.Series(
    best_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nFeature Importance:")
print(importance)


# -----------------------------
# SAVE MODEL
# -----------------------------

os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/house_price_model.pkl"
)

print("\nModel saved successfully.")å