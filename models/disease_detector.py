import os
import numpy as np

class DiseaseDetector:
    """
    Plant disease detector using a CNN model (MobileNetV2).
    Falls back to color-analysis heuristic if model is unavailable.
    """

    # PlantVillage-style class labels
    DISEASE_LABELS = [
        "Apple - Apple Scab",
        "Apple - Black Rot",
        "Apple - Cedar Apple Rust",
        "Apple - Healthy",
        "Cherry - Powdery Mildew",
        "Cherry - Healthy",
        "Corn - Cercospora Leaf Spot",
        "Corn - Common Rust",
        "Corn - Northern Leaf Blight",
        "Corn - Healthy",
        "Grape - Black Rot",
        "Grape - Leaf Blight",
        "Grape - Healthy",
        "Potato - Early Blight",
        "Potato - Late Blight",
        "Potato - Healthy",
        "Rice - Leaf Blight",
        "Rice - Brown Spot",
        "Rice - Healthy",
        "Tomato - Bacterial Spot",
        "Tomato - Early Blight",
        "Tomato - Late Blight",
        "Tomato - Leaf Mold",
        "Tomato - Mosaic Virus",
        "Tomato - Healthy",
        "Wheat - Leaf Rust",
        "Wheat - Stripe Rust",
        "Wheat - Healthy",
    ]

    TREATMENTS = {
        "Scab":              "Apply Captan or Mancozeb fungicide. Remove fallen leaves.",
        "Black Rot":         "Prune infected parts. Apply Bordeaux mixture or Myclobutanil.",
        "Cedar Apple Rust":  "Apply Myclobutanil fungicide during early spring.",
        "Powdery Mildew":    "Spray neem oil or potassium bicarbonate. Improve air circulation.",
        "Cercospora":        "Apply Azoxystrobin fungicide. Rotate crops next season.",
        "Common Rust":       "Apply Propiconazole. Plant rust-resistant varieties.",
        "Northern Leaf Blight": "Use Mancozeb or Chlorothalonil. Avoid overhead irrigation.",
        "Early Blight":      "Apply Chlorothalonil. Remove infected lower leaves.",
        "Late Blight":       "Apply Metalaxyl + Mancozeb. Destroy infected plants immediately.",
        "Leaf Blight":       "Apply Tricyclazole for rice. Improve drainage in field.",
        "Brown Spot":        "Apply Propiconazole. Maintain proper nitrogen levels.",
        "Bacterial Spot":    "Apply copper-based bactericide. Avoid working in wet fields.",
        "Leaf Mold":         "Improve greenhouse ventilation. Apply Chlorothalonil.",
        "Mosaic Virus":      "No chemical cure. Remove infected plants. Control aphids with insecticide.",
        "Stripe Rust":       "Apply Tebuconazole fungicide. Plant resistant varieties.",
        "Leaf Rust":         "Apply Propiconazole or Trifloxystrobin.",
        "Healthy":           "✅ No disease detected. Continue regular monitoring.",
    }

    def __init__(self):
        self.model = None
        self.img_size = (224, 224)
        self._load_model()

    def _load_model(self):
        """Try to load a saved Keras/TF model."""
        try:
            import tensorflow as tf
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(base_dir, "models", "disease_model.h5")

            if os.path.exists(model_path):
                self.model = tf.keras.models.load_model(model_path)
                print("[DiseaseDetector] Deep learning model loaded.")
            else:
                print("[DiseaseDetector] No saved model found. Using heuristic detection.")
        except ImportError:
            print("[DiseaseDetector] TensorFlow not installed. Using heuristic detection.")
        except Exception as e:
            print(f"[DiseaseDetector] Model load error: {e}")

    def detect(self, uploaded_file):
        """Detect plant disease from uploaded image."""
        if self.model is not None:
            return self._deep_learning_detect(uploaded_file)
        else:
            return self._heuristic_detect(uploaded_file)

    def _deep_learning_detect(self, uploaded_file):
        """Use trained CNN model for disease detection."""
        try:
            import tensorflow as tf
            from PIL import Image
            import io

            # Read and preprocess image
            img_bytes = uploaded_file.read()
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            img = img.resize(self.img_size)
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Predict
            predictions = self.model.predict(img_array)
            class_idx = np.argmax(predictions[0])
            confidence = predictions[0][class_idx] * 100

            if class_idx < len(self.DISEASE_LABELS):
                label = self.DISEASE_LABELS[class_idx]
            else:
                label = "Unknown"

            treatment = self._get_treatment(label)
            return f"{label} ({confidence:.1f}% confidence)\n\n💊 Treatment: {treatment}"

        except Exception as e:
            return f"Deep learning detection failed: {e}"

    def _heuristic_detect(self, uploaded_file):
        """
        Color-based heuristic leaf disease detection.
        Analyzes pixel color distribution to estimate disease likelihood.
        """
        try:
            from PIL import Image
            import io

            img_bytes = uploaded_file.read()
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            img = img.resize((100, 100))  # Resize for speed
            pixels = np.array(img)

            r = pixels[:, :, 0].mean()
            g = pixels[:, :, 1].mean()
            b = pixels[:, :, 2].mean()

            # Heuristic rules based on color dominance
            if g > r and g > b and g > 80:
                result = "Healthy Leaf"
                confidence = 72
            elif r > g and r > 100:
                result = "Possible Leaf Rust / Red Spot"
                confidence = 65
            elif r > 150 and g > 100 and b < 80:
                result = "Possible Early Blight (yellow-brown spots)"
                confidence = 60
            elif r < 80 and g < 80 and b < 80:
                result = "Possible Leaf Blight (dark/necrotic tissue)"
                confidence = 58
            elif r > 180 and g > 150:
                result = "Possible Powdery Mildew (pale/white coating)"
                confidence = 55
            else:
                result = "Uncertain — upload a clearer close-up of the leaf"
                confidence = 30

            treatment = self._get_treatment(result)
            note = "\n\n⚠️ Note: For accurate results, train with PlantVillage dataset."
            return f"{result} (~{confidence}% confidence)\n\n💊 Treatment: {treatment}{note}"

        except Exception as e:
            return f"Heuristic detection error: {e}"

    def _get_treatment(self, label):
        """Match disease label to treatment advice."""
        for keyword, treatment in self.TREATMENTS.items():
            if keyword.lower() in label.lower():
                return treatment
        return "⚕️ Consult your local agricultural extension officer for treatment advice."
