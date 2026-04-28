from fastapi import FastAPI
from pydantic import BaseModel

from src.weather.weather_service import get_weather
from src.recommendation.recommendation_engine import generate_recommendation
from src.prediction.predict_service import predict_next_price


app = FastAPI(
    title="Agri Price Forecasting API",
    version="2.0"
)


class PredictionRequest(BaseModel):
    market: str
    commodity: str


@app.get("/")
def home():
    return {
        "message": "Agri Price Forecasting API Running"
    }


@app.post("/predict")
def predict_price(request: PredictionRequest):
    """
    Real model prediction + weather + recommendation
    """

    prediction = predict_next_price(
        market=request.market,
        commodity=request.commodity
    )

    if not prediction:
        return {
            "error": "No historical data found for given market and commodity"
        }

    weather = get_weather(request.market)

    if not weather:
        return {
            "error": "Weather data unavailable"
        }

    recommendation = generate_recommendation(
        current_price=prediction["current_price"],
        predicted_price=prediction["predicted_price"],
        weather_code=weather["weather_code"]
    )

    return {
        "market": request.market,
        "commodity": request.commodity,
        "latest_available_date": prediction["latest_date"],
        "current_price": prediction["current_price"],
        "predicted_next_price": prediction["predicted_price"],
        "weather": weather,
        "recommendation": recommendation
    }