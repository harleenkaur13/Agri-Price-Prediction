import requests


def get_coordinates(city_name):
    """
    Get latitude and longitude using Open-Meteo Geocoding API
    """

    geo_url = "https://geocoding-api.open-meteo.com/v1/search"

    params = {
        "name": city_name,
        "count": 1,
        "language": "en",
        "format": "json"
    }

    response = requests.get(geo_url, params=params)

    if response.status_code != 200:
        print("Geocoding API Error")
        return None

    data = response.json()

    if "results" not in data:
        print("City not found")
        return None

    result = data["results"][0]

    return {
        "latitude": result["latitude"],
        "longitude": result["longitude"],
        "name": result["name"]
    }


def get_weather(city_name):
    """
    Fetch current weather using Open-Meteo API
    """

    location = get_coordinates(city_name)

    if not location:
        return None

    weather_url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": location["latitude"],
        "longitude": location["longitude"],
        "current_weather": True,
        "hourly": "relative_humidity_2m,precipitation",
        "forecast_days": 3
    }

    response = requests.get(weather_url, params=params)

    if response.status_code != 200:
        print("Weather API Error")
        return None

    data = response.json()

    weather_info = {
        "city": location["name"],
        "temperature": data["current_weather"]["temperature"],
        "wind_speed": data["current_weather"]["windspeed"],
        "weather_code": data["current_weather"]["weathercode"],
        "current_time": data["current_weather"]["time"]
    }

    return weather_info


if __name__ == "__main__":
    city = "Ludhiana"

    result = get_weather(city)

    if result:
        print("\nCurrent Weather Data:")
        for key, value in result.items():
            print(f"{key}: {value}")