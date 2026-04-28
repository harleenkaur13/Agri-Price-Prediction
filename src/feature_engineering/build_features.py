import pandas as pd
import numpy as np
import os

INPUT_PATH = "data/processed/clean_dataset.csv"
OUTPUT_PATH = "data/processed/featured_dataset.csv"


def create_time_features(df):
    """
    Create calendar-based features
    """
    df["Arrival_Date"] = pd.to_datetime(df["Arrival_Date"])

    df["day"] = df["Arrival_Date"].dt.day
    df["month"] = df["Arrival_Date"].dt.month
    df["year"] = df["Arrival_Date"].dt.year
    df["weekday"] = df["Arrival_Date"].dt.weekday
    df["week_of_year"] = df["Arrival_Date"].dt.isocalendar().week.astype(int)
    df["quarter"] = df["Arrival_Date"].dt.quarter
    df["is_weekend"] = df["weekday"].apply(
        lambda x: 1 if x >= 5 else 0
    )

    return df


def create_lag_features(df):
    """
    Create lag + rolling features separately
    for each Market + Commodity pair
    """

    df = df.sort_values(
        by=["Market", "Commodity", "Arrival_Date"]
    )

    group_cols = ["Market", "Commodity"]

    # -----------------------------
    # Pure lag features
    # -----------------------------
    df["price_lag_1"] = df.groupby(group_cols)["Modal_Price"].shift(1)
    df["price_lag_3"] = df.groupby(group_cols)["Modal_Price"].shift(3)
    df["price_lag_7"] = df.groupby(group_cols)["Modal_Price"].shift(7)

    # -----------------------------
    # Rolling average features
    # -----------------------------
    df["moving_avg_3"] = (
        df.groupby(group_cols)["Modal_Price"]
        .transform(lambda x: x.shift(1).rolling(3).mean())
    )

    df["moving_avg_7"] = (
        df.groupby(group_cols)["Modal_Price"]
        .transform(lambda x: x.shift(1).rolling(7).mean())
    )

    df["moving_avg_14"] = (
        df.groupby(group_cols)["Modal_Price"]
        .transform(lambda x: x.shift(1).rolling(14).mean())
    )

    # -----------------------------
    # Volatility feature
    # -----------------------------
    df["price_std_7"] = (
        df.groupby(group_cols)["Modal_Price"]
        .transform(lambda x: x.shift(1).rolling(7).std())
    )

    # -----------------------------
    # Momentum feature
    # -----------------------------
    df["price_momentum"] = (
        df["price_lag_1"] - df["price_lag_7"]
    )

    return df


def build_features():
    print("Loading clean dataset...")

    df = pd.read_csv(INPUT_PATH)

    print(f"Initial Shape: {df.shape}")

    # -----------------------------
    # Time Features
    # -----------------------------
    df = create_time_features(df)

    print("Time features created.")

    # -----------------------------
    # Lag + Rolling Features
    # -----------------------------
    df = create_lag_features(df)

    print("Lag features created.")

    # -----------------------------
    # Remove rows with NaN created
    # due to lag features
    # -----------------------------
    df = df.dropna().reset_index(drop=True)

    print(f"After dropping NaNs: {df.shape}")

    # -----------------------------
    # Save final featured dataset
    # -----------------------------
    os.makedirs("data/processed", exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nFeature engineering completed successfully.")
    print(f"Final Shape: {df.shape}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    build_features()