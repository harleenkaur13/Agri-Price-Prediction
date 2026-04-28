def weather_risk_check(weather_code):
    """
    Open-Meteo weather code based risk detection
    """

    risky_weather_codes = [
        51, 53, 55,     # drizzle
        61, 63, 65,     # rain
        71, 73, 75,     # snow
        80, 81, 82,     # rain showers
        95, 96, 99      # thunderstorm
    ]

    if weather_code in risky_weather_codes:
        return True

    return False


def generate_recommendation(
    current_price,
    predicted_price,
    weather_code
):
    """
    Generate farmer-friendly recommendation
    """

    threshold = 100  # rupees threshold

    risky_weather = weather_risk_check(weather_code)

    price_difference = predicted_price - current_price

    # -----------------------------------
    # Rule 1: Weather risk dominates
    # -----------------------------------
    if risky_weather:
        return {
            "decision": "SELL NOW",
            "reason": "Bad weather expected. Risk of mandi disruption."
        }

    # -----------------------------------
    # Rule 2: Significant future gain
    # -----------------------------------
    if price_difference > threshold:
        return {
            "decision": "WAIT",
            "reason": "Higher price expected in coming days."
        }

    # -----------------------------------
    # Rule 3: Price likely to fall
    # -----------------------------------
    if price_difference < -threshold:
        return {
            "decision": "SELL NOW",
            "reason": "Price drop expected soon."
        }

    # -----------------------------------
    # Rule 4: Stable condition
    # -----------------------------------
    return {
        "decision": "SELL TODAY",
        "reason": "Price expected to remain stable."
    }


if __name__ == "__main__":
    current_price = 3200
    predicted_price = 3350
    weather_code = 0

    result = generate_recommendation(
        current_price,
        predicted_price,
        weather_code
    )

    print("\nRecommendation Result:")
    print(f"Decision : {result['decision']}")
    print(f"Reason   : {result['reason']}")