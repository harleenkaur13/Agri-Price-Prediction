import pandas as pd
import numpy as np
import os
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


INPUT_PATH = "data/processed/featured_dataset.csv"
MODEL_PATH = "models/best_model.pkl"


TARGET_COLUMN = "Modal_Price"

DROP_COLUMNS = [
    "Arrival_Date",
    "Modal_Price"
]

CATEGORICAL_COLUMNS = [
    "State",
    "District",
    "Market",
    "Commodity",
    "Variety",
    "Grade"
]


def evaluate_model(model_name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"\n--- {model_name} Results ---")
    print(f"MAE  : {mae:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R²   : {r2:.4f}")

    return mae


def train_model():
    print("Loading featured dataset...")

    df = pd.read_csv(INPUT_PATH)

    print(f"Dataset Shape: {df.shape}")

    # -----------------------------------
    # Sort by date for proper time split
    # -----------------------------------
    df["Arrival_Date"] = pd.to_datetime(df["Arrival_Date"])
    df = df.sort_values("Arrival_Date").reset_index(drop=True)

    # -----------------------------------
    # Features and Target
    # -----------------------------------
    X = df.drop(columns=DROP_COLUMNS)
    y = df[TARGET_COLUMN]

    # -----------------------------------
    # Time-based train-test split
    # Last 20% = Test
    # -----------------------------------
    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    print(f"Train Shape: {X_train.shape}")
    print(f"Test Shape : {X_test.shape}")

    # -----------------------------------
    # OneHot Encoding
    # -----------------------------------
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS
            )
        ],
        remainder="passthrough"
    )

    # -----------------------------------
    # Model 1: Random Forest
    # -----------------------------------
    rf_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    print("\nTraining Random Forest...")

    rf_pipeline.fit(X_train, y_train)

    rf_pred = rf_pipeline.predict(X_test)

    rf_mae = evaluate_model(
        "Random Forest",
        y_test,
        rf_pred
    )

    # -----------------------------------
    # Model 2: XGBoost
    # -----------------------------------
    xgb_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        (
            "model",
            XGBRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=8,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42
            )
        )
    ])

    print("\nTraining XGBoost...")

    xgb_pipeline.fit(X_train, y_train)

    xgb_pred = xgb_pipeline.predict(X_test)

    xgb_mae = evaluate_model(
        "XGBoost",
        y_test,
        xgb_pred
    )

    # -----------------------------------
    # Save Best Model
    # -----------------------------------
    os.makedirs("models", exist_ok=True)

    if xgb_mae < rf_mae:
        best_model = xgb_pipeline
        best_name = "XGBoost"
    else:
        best_model = rf_pipeline
        best_name = "Random Forest"

    joblib.dump(best_model, MODEL_PATH)

    print(f"\nBest Model Saved: {best_name}")
    print(f"Saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()