import pandas as pd
import os

RAW_DATA_PATH = "data/raw"
OUTPUT_PATH = "data/processed/master_dataset.csv"


def merge_csv_files():
    all_dataframes = []

    for file in os.listdir(RAW_DATA_PATH):
        if file.endswith(".csv"):
            file_path = os.path.join(RAW_DATA_PATH, file)

            print(f"Reading: {file}")

            try:
                df = pd.read_csv(file_path)
                df["source_file"] = file
                all_dataframes.append(df)

            except Exception as e:
                print(f"Error reading {file}: {e}")

    if not all_dataframes:
        print("No CSV files found.")
        return

    master_df = pd.concat(all_dataframes, ignore_index=True)

    os.makedirs("data/processed", exist_ok=True)
    master_df.to_csv(OUTPUT_PATH, index=False)

    print("\nMerge completed successfully.")
    print(f"Final Shape: {master_df.shape}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    merge_csv_files()