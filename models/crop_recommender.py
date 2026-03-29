import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

class CropRecommender:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        self._load_and_train()

    def _load_and_train(self):
        """Load CSV and train the model automatically."""
        try:
            # Look for CSV in data/ folder
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            csv_path = os.path.join(base_dir, "data", "crop_recommendation.csv")

            df = pd.read_csv(csv_path)

            # Expected columns: N, P, K, temperature, humidity, ph, rainfall, label
            X = df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
            y = self.label_encoder.fit_transform(df["label"])

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            self.model.fit(X_train, y_train)
            self.is_trained = True

            accuracy = self.model.score(X_test, y_test)
            print(f"[CropRecommender] Model trained. Accuracy: {accuracy:.2%}")

        except FileNotFoundError:
            print("[CropRecommender] WARNING: crop_recommendation.csv not found in data/ folder.")
            self.is_trained = False
        except Exception as e:
            print(f"[CropRecommender] ERROR during training: {e}")
            self.is_trained = False

    def predict(self, N, P, K, temperature, humidity, ph, rainfall):
        """Predict the best crop for given conditions."""
        if not self.is_trained:
            return self._rule_based_predict(N, P, K, temperature, humidity, ph, rainfall)

        try:
            input_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]],
                                      columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"])
            prediction = self.model.predict(input_data)[0]
            crop_name = self.label_encoder.inverse_transform([prediction])[0]

            # Also get top 3 recommendations
            probabilities = self.model.predict_proba(input_data)[0]
            top3_indices = np.argsort(probabilities)[-3:][::-1]
            top3_crops = self.label_encoder.inverse_transform(top3_indices)
            top3_probs = probabilities[top3_indices]

            result = f"{crop_name.capitalize()}\n\n🏆 Top 3 Recommendations:\n"
            for crop, prob in zip(top3_crops, top3_probs):
                result += f"  • {crop.capitalize()} ({prob*100:.1f}%)\n"

            return result

        except Exception as e:
            return f"Prediction error: {e}"

    def _rule_based_predict(self, N, P, K, temperature, humidity, ph, rainfall):
        """Fallback rule-based prediction when no CSV is available."""
        if temperature > 30 and humidity > 80 and rainfall > 200:
            return "Rice (Rule-based: high temp, humidity & rainfall)"
        elif temperature > 25 and ph < 7 and N > 80:
            return "Maize (Rule-based: warm, slightly acidic, high nitrogen)"
        elif temperature < 20 and humidity < 60:
            return "Wheat (Rule-based: cool and dry conditions)"
        elif rainfall > 150 and humidity > 70:
            return "Sugarcane (Rule-based: high rainfall & humidity)"
        elif K > 40 and ph > 6:
            return "Cotton (Rule-based: high potassium, neutral soil)"
        else:
            return "Soybean (Rule-based: general conditions)"
