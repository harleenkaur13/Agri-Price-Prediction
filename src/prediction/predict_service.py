import pandas as pd
import joblib

FEATURED_DATA_PATH = "data/processed/featured_dataset.csv"
MODEL_PATH = "models/best_model.pkl"


def load_latest_record(market, commodity):
    """
    Fetch latest available historical row
    for given market + commodity
    """

    df = pd.read_csv(FEATURED_DATA_PATH)

    df["Arrival_Date"] = pd.to_datetime(df["Arrival_Date"])

    filtered = df[
        (df["Market"].str.lower() == market.lower()) &
        (df["Commodity"].str.lower() == commodity.lower())
    ].copy()

    if filtered.empty:
        return None

    latest_row = filtered.sort_values(
        by="Arrival_Date",
        ascending=False
    ).iloc[0]

    return latest_row


def predict_next_price(market, commodity):
    """
    Use trained model for real prediction
    """

    latest_record = load_latest_record(
        market,
        commodity
    )

    if latest_record is None:
        return None

    model = joblib.load(MODEL_PATH)

    # Keep exact training features
    input_data = latest_record.drop(
        labels=["Arrival_Date", "Modal_Price"]
    )

    input_df = pd.DataFrame([input_data])

    predicted_price = model.predict(input_df)[0]

    return {
        "current_price": float(latest_record["Modal_Price"]),
        "predicted_price": round(float(predicted_price), 2),
        "latest_date": str(latest_record["Arrival_Date"].date())
    }