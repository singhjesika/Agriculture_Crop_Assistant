import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import streamlit as st
import pandas as pd
import plotly.express as px

from models.crop_recommender import CropRecommender
from models.fertilizer import FertilizerAdvisor
from models.yield_predictor import YieldPredictor
from models.disease_detector import DiseaseDetector
from services.weather_service import WeatherService


st.set_page_config(page_title="🌾 Agriculture Crop Assistant", layout="wide")

st.title("🌾 Agriculture Crop Assistant System")

menu = st.sidebar.selectbox(
    "Select Service",
    ["🌱 Crop Recommendation", "🧪 Fertilizer Suggestion", "📈 Yield Prediction", "🍃 Disease Detection", "⛅ Weather Info"]
)

@st.cache_resource
def load_crop_model():
    return CropRecommender()

@st.cache_resource
def load_fertilizer_model():
    return FertilizerAdvisor()

@st.cache_resource
def load_yield_model():
    return YieldPredictor()

@st.cache_resource
def load_disease_model():
    return DiseaseDetector()


# ------------------ Crop Recommendation ------------------
if menu == "🌱 Crop Recommendation":
    st.header("🌱 Crop Recommendation")

    col1, col2 = st.columns(2)

    with col1:
        N = st.number_input("Nitrogen (kg/ha)", min_value=0, max_value=200, value=50, step=1)
        P = st.number_input("Phosphorus (kg/ha)", min_value=0, max_value=200, value=40, step=1)
        K = st.number_input("Potassium (kg/ha)", min_value=0, max_value=200, value=40, step=1)
        ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1, format="%.1f")

    with col2:
        temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=60.0, value=25.0, step=0.5, format="%.1f")
        humidity = st.number_input("Humidity (%)", min_value=0, max_value=100, value=70, step=1)
        rainfall = st.number_input("Rainfall (mm)", min_value=0, max_value=5000, value=100, step=1)

    if st.button("🌱 Recommend Crop"):
        model = load_crop_model()
        result = model.predict(N, P, K, temperature, humidity, ph, rainfall)
        st.success(f"🌱 Recommended Crop: {result}")

        st.subheader("📊 Your Soil Profile")
        soil_data = {"Nutrient": ["Nitrogen", "Phosphorus", "Potassium"], "Value (kg/ha)": [N, P, K]}
        st.bar_chart(pd.DataFrame(soil_data).set_index("Nutrient"))

        st.subheader("💡 Soil pH Advisory")
        if ph < 5.5:
            st.warning("⚠️ Soil is too acidic. Consider adding lime to raise pH.")
        elif ph > 7.5:
            st.warning("⚠️ Soil is too alkaline. Consider adding sulfur or organic matter.")
        else:
            st.info("✅ Soil pH is in a healthy range for most crops.")


# ------------------ Fertilizer Suggestion ------------------
elif menu == "🧪 Fertilizer Suggestion":
    st.header("🧪 Fertilizer Suggestion")

    crop = st.text_input("Crop Name")

    col1, col2 = st.columns(2)
    with col1:
        nitrogen = st.number_input("Nitrogen Level (kg/ha)", min_value=0, max_value=200, value=30, step=1)
        phosphorus = st.number_input("Phosphorus Level (kg/ha)", min_value=0, max_value=200, value=30, step=1)
    with col2:
        potassium = st.number_input("Potassium Level (kg/ha)", min_value=0, max_value=200, value=30, step=1)
        area = st.number_input("Field Area (acres)", min_value=1, max_value=1000, value=1, step=1)

    if st.button("🧪 Suggest Fertilizer"):
        fert = load_fertilizer_model()
        result = fert.suggest(crop, nitrogen, phosphorus, potassium)
        st.success(f"🧪 Suggested Fertilizer: {result}")

        st.subheader("⚠️ Deficiency Advisory")
        if nitrogen < 20:
            st.warning("🟡 Low Nitrogen → Apply Urea or Ammonium Nitrate")
        if phosphorus < 15:
            st.warning("🟠 Low Phosphorus → Apply DAP (Di-Ammonium Phosphate)")
        if potassium < 15:
            st.warning("🔴 Low Potassium → Apply MOP (Muriate of Potash)")

        st.subheader("📦 Estimated Quantity Needed")
        st.info(f"For {area} acres → Apply approximately **{round(area * 50)} kg** of recommended fertilizer.")


# ------------------ Yield Prediction ------------------
elif menu == "📈 Yield Prediction":
    st.header("📈 Yield Prediction")

    col1, col2 = st.columns(2)
    with col1:
        crop = st.text_input("Crop Name")
        area = st.number_input("Area (acres)", min_value=1, max_value=1000, value=1, step=1)
        rainfall = st.number_input("Rainfall (mm)", min_value=0, max_value=5000, value=100, step=1)
    with col2:
        temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=60.0, value=25.0, step=0.5, format="%.1f")
        humidity = st.number_input("Humidity (%)", min_value=0, max_value=100, value=70, step=1)
        market_price = st.number_input("Market Price (₹/quintal)", min_value=0, value=2000, step=100)
        input_cost = st.number_input("Input Cost (₹)", min_value=0, value=5000, step=500)

    if st.button("📈 Predict Yield"):
        yp = load_yield_model()
        result = yp.predict(crop, area, rainfall, temperature, humidity)
        st.success(f"📈 Predicted Yield: {result}")

        st.subheader("💰 Profit Estimator")
        try:
            yield_value = float(str(result).split()[0])
            revenue = yield_value * market_price
            profit = revenue - input_cost
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Estimated Revenue", f"₹{revenue:,.0f}")
            col_b.metric("Input Cost", f"₹{input_cost:,.0f}")
            col_c.metric("Net Profit", f"₹{profit:,.0f}", delta=f"{'Profit' if profit > 0 else 'Loss'}")
        except:
            st.info("Enter numeric yield to see profit estimate.")

        st.subheader("📊 Yield Trend (Last 5 Years)")
        trend_data = pd.DataFrame({
            "Year": [2020, 2021, 2022, 2023, 2024],
            "Yield (quintals)": [18, 20, 17, 22, 21]
        })
        fig = px.line(trend_data, x="Year", y="Yield (quintals)", markers=True, title=f"{crop} Yield Trend")
        st.plotly_chart(fig, use_container_width=True)


# ------------------ Disease Detection ------------------
elif menu == "🍃 Disease Detection":
    st.header("🍃 Disease Detection")

    input_method = st.radio("Choose Input Method", ["📁 Upload Image", "📷 Use Camera"])

    if input_method == "📁 Upload Image":
        uploaded_file = st.file_uploader("🍃 Upload Leaf Image", type=["jpg", "png", "jpeg"])
    else:
        uploaded_file = st.camera_input("📷 Take a Photo of the Leaf")

    if uploaded_file is not None:
        st.image(uploaded_file, caption="🍃 Uploaded Image", use_container_width=True)

        detector = load_disease_model()
        result = detector.detect(uploaded_file)

    # Extract disease name and confidence from result
        result_str = str(result)
        lines = result_str.split("\n")
        first_line = lines[0]  # e.g. "Healthy Leaf (~72% confidence)"

    # Extract confidence number
        try:
            confidence = int(''.join(filter(str.isdigit, first_line.split("%")[0][-3:])))
        except:
            confidence = 70

    # Extract disease label
        disease_label = first_line.split("(")[0].strip()

        st.success(f"🔍 Disease Detected: {disease_label}")

    # Show confidence bar
        st.subheader("📊 Detection Confidence")
        st.progress(confidence)
        st.caption(f"{confidence}% confidence")

    # Show full result details
        if len(lines) > 1:
            for line in lines[1:]:
                if line.strip():
                    st.info(line.strip())

# ------------------ Weather Info ------------------
elif menu == "⛅ Weather Info":
    st.header("⛅ Weather Information")

    st.caption("💡 Tip: Enter your nearest town or district name for accurate results.")
    city = st.text_input("Enter City Name", placeholder="e.g. Lucknow, Pilibhit, Agra")

    if st.button("⛅ Get Weather"):
        weather = WeatherService()
        result = weather.get_weather(city)
        st.write(result)

        st.subheader("🌾 Farming Advisory")
        if isinstance(result, dict):
            temp = result.get("temperature", result.get("temp", 0))
            humidity = result.get("humidity", 0)
            rain_chance = result.get("rain_probability", 0)
            condition = result.get("condition", "").lower()

            if "rain" in condition or rain_chance > 70:
                st.warning("🌧️ High chance of rain. Avoid irrigation and harvesting today.")
            if humidity > 80:
                st.warning("💧 High humidity detected. Watch out for fungal disease risk.")
            if temp > 38:
                st.warning("🌡️ Extreme heat. Ensure crops are adequately watered.")
            elif temp > 30:
                st.warning("☀️ Hot conditions. Ensure adequate soil moisture for crops.")
            elif temp < 10:
                st.warning("❄️ Cold conditions. Protect crops from frost damage.")
            else:
                st.success("✅ Weather conditions are favorable for farming today.")

# python -m streamlit run crop.py
                