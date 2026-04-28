import pandas as pd
import numpy as np
import os

INPUT_PATH = "data/processed/master_dataset.csv"
OUTPUT_PATH = "data/processed/clean_dataset.csv"

FINAL_COMMODITIES = [
    "Potato",
    "Tomato",
    "Onion",
    "Green Chilli",
    "Apple"
]

REQUIRED_COLUMNS = [
    "State",
    "District",
    "Market",
    "Commodity",
    "Variety",
    "Grade",
    "Arrival_Date",
    "Min_Price",
    "Max_Price",
    "Modal_Price"
]


def remove_outliers_iqr(df, column):
    """
    Removes extreme outliers using IQR method
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    df = df[
        (df[column] >= lower_bound) &
        (df[column] <= upper_bound)
    ]

    return df


def preprocess_data():
    print("Loading master dataset...")

    df = pd.read_csv(INPUT_PATH)

    print(f"Initial Shape: {df.shape}")

    # -----------------------------
    # Remove duplicates
    # -----------------------------
    df = df.drop_duplicates()

    print(f"After removing duplicates: {df.shape}")

    # -----------------------------
    # Keep only selected commodities
    # -----------------------------
    df = df[
        df["Commodity"].isin(FINAL_COMMODITIES)
    ]

    print(f"After commodity filtering: {df.shape}")

    # -----------------------------
    # Keep only required columns
    # -----------------------------
    df = df[REQUIRED_COLUMNS]

    # -----------------------------
    # Convert date column
    # -----------------------------
    df["Arrival_Date"] = pd.to_datetime(
        df["Arrival_Date"],
        dayfirst=True,
        errors="coerce"
    )

    df = df.dropna(subset=["Arrival_Date"])

    # -----------------------------
    # Remove invalid prices
    # -----------------------------
    df = df[
        (df["Modal_Price"] > 0) &
        (df["Min_Price"] > 0) &
        (df["Max_Price"] > 0)
    ]

    print(f"After invalid price removal: {df.shape}")

    # -----------------------------
    # Outlier handling
    # -----------------------------
    df = remove_outliers_iqr(df, "Modal_Price")

    print(f"After outlier removal: {df.shape}")

    # -----------------------------
    # Sorting for time-series work
    # -----------------------------
    df = df.sort_values(
        by=["Market", "Commodity", "Arrival_Date"]
    ).reset_index(drop=True)

    # -----------------------------
    # Save final clean dataset
    # -----------------------------
    os.makedirs("data/processed", exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nPreprocessing completed successfully.")
    print(f"Final Shape: {df.shape}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    preprocess_data()