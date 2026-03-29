import random

class WeatherService:

    def get_weather(self, city):
        # Dummy weather data 
        data = {
            "city": city,
            "temp": random.randint(20, 35),
            "humidity": random.randint(40, 90),
            "condition": random.choice(["Sunny", "Cloudy", "Rainy"])
        }
        return data

    def generate_advice(self, data, crop):
        advice = []

        if data["temp"] > 30:
            advice.append("High temperature - Irrigate crops regularly")

        if data["humidity"] > 80:
            advice.append("High humidity - Watch for fungal diseases")

        if data["condition"] == "Rainy":
            advice.append("Rain expected - Avoid fertilizer today")

        if len(advice) == 0:
            advice.append("Weather conditions are good for crops")

        return advice