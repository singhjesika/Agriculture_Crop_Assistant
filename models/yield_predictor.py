import pandas as pd
import numpy as np
import os
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

class YieldPredictor:
    def __init__(self):
        self.model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        self._load_and_train()

    def _load_and_train(self):
        """Load yield CSV and train regression model."""
        try:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            csv_path = os.path.join(base_dir, "data", "yield.csv")

            df = pd.read_csv(csv_path)
            df.columns = df.columns.str.lower().str.strip()

            # Expected columns: crop, area, rainfall, temperature, humidity, yield
            required = {"crop", "area", "rainfall", "temperature", "humidity", "yield"}
            if not required.issubset(df.columns):
                print(f"[YieldPredictor] Missing columns. Found: {list(df.columns)}")
                return

            df.dropna(inplace=True)
            df["crop_encoded"] = self.label_encoder.fit_transform(df["crop"])

            X = df[["crop_encoded", "area", "rainfall", "temperature", "humidity"]]
            y = df["yield"]

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            self.model.fit(X_train, y_train)
            self.is_trained = True

            score = self.model.score(X_test, y_test)
            print(f"[YieldPredictor] Model trained. R² Score: {score:.4f}")

        except FileNotFoundError:
            print("[YieldPredictor] WARNING: yield.csv not found in data/ folder.")
        except Exception as e:
            print(f"[YieldPredictor] ERROR: {e}")

    def predict(self, crop, area, rainfall, temperature, humidity):
        """Predict crop yield in quintals."""
        crop = crop.strip().lower() if crop else "wheat"

        if not self.is_trained:
            return self._rule_based_predict(crop, area, rainfall, temperature, humidity)

        try:
            # Encode crop
            if crop in self.label_encoder.classes_:
                crop_encoded = self.label_encoder.transform([crop])[0]
            else:
                # Use most similar known crop
                print(f"[YieldPredictor] Unknown crop '{crop}'. Using average encoding.")
                crop_encoded = 0

            input_data = pd.DataFrame(
                [[crop_encoded, area, rainfall, temperature, humidity]],
                columns=["crop_encoded", "area", "rainfall", "temperature", "humidity"]
            )

            predicted_yield = self.model.predict(input_data)[0]
            predicted_yield = max(0, round(predicted_yield, 2))

            return f"{predicted_yield} quintals"

        except Exception as e:
            return f"Prediction error: {e}"

    def _rule_based_predict(self, crop, area, rainfall, temperature, humidity):
        """Fallback yield estimates based on averages (quintals/acre)."""
        base_yields = {
            "rice":      22,
            "wheat":     18,
            "maize":     25,
            "sugarcane": 300,
            "cotton":    8,
            "soybean":   10,
            "potato":    100,
            "tomato":    120,
            "onion":     80,
            "groundnut": 12,
        }

        base = base_yields.get(crop, 15)  # default 15 quintals/acre

        # Adjust for conditions
        rain_factor   = min(1.2, max(0.7, rainfall / 100))
        temp_factor   = 1.0 if 20 <= temperature <= 35 else 0.85
        humid_factor  = 1.0 if 50 <= humidity <= 80 else 0.9

        estimated = round(base * area * rain_factor * temp_factor * humid_factor, 2)
        return f"{estimated} quintals (rule-based estimate)"
