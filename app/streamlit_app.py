import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
import shap
import joblib
import sys
from pathlib import Path

# Ensure project root is importable when Streamlit runs this script from app/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"

from src.feature_engineering import add_features

st.set_page_config(page_title="House Price Prediction", layout="wide")
st.title("🏠 House Price Prediction with SHAP Explainability")

# Load local model for SHAP
model = joblib.load(MODEL_PATH)

# Sidebar inputs
st.sidebar.header("Input Features")
MedInc = st.sidebar.slider("Median Income", 0.0, 15.0, 5.0)
HouseAge = st.sidebar.slider("House Age", 1, 100, 20)
AveRooms = st.sidebar.slider("Average Rooms", 1.0, 15.0, 5.0)
AveBedrms = st.sidebar.slider("Average Bedrooms", 0.5, 5.0, 1.0)
Population = st.sidebar.slider("Population", 1, 5000, 300)
AveOccup = st.sidebar.slider("Average Occupancy", 1.0, 10.0, 3.0)
Latitude = st.sidebar.slider("Latitude", 32.0, 42.0, 37.0)
Longitude = st.sidebar.slider("Longitude", -125.0, -114.0, -122.0)

# Prepare input dataframe
input_data = pd.DataFrame([{
    "MedInc": MedInc,
    "HouseAge": HouseAge,
    "AveRooms": AveRooms,
    "AveBedrms": AveBedrms,
    "Population": Population,
    "AveOccup": AveOccup,
    "Latitude": Latitude,
    "Longitude": Longitude
}])

# Apply the same feature engineering used in training.
model_input = add_features(input_data)

st.subheader("📊 Input Data")
st.write(input_data)

# Predict button
if st.button("Predict Price"):
    try:
        # Call FastAPI
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=input_data.to_dict(orient="records")[0],
            timeout=10,
        )
        response.raise_for_status()

        prediction = response.json().get("prediction")
        if prediction is None:
            raise ValueError("Prediction value is missing in API response")

        st.success(f"💰 Predicted Price(in dollars): {prediction:.2f}")

        # SHAP Explainability
        st.subheader("🧠 Model Explainability (SHAP)")

        scaler = model.named_steps["scaler"]
        model_step = model.named_steps["model"]
        transformed_input = scaler.transform(model_input)
        feature_names = model_input.columns.tolist()
        explainer = shap.Explainer(model_step, transformed_input, feature_names=feature_names)
        shap_values = explainer(transformed_input)

        # SHAP bar plot
        fig, _ = plt.subplots()
        shap.plots.bar(shap_values[0], show=False)
        st.pyplot(fig)

        # SHAP waterfall plot
        st.subheader("📉 Feature Contributions")
        fig2, _ = plt.subplots()
        shap.plots.waterfall(shap_values[0], show=False)
        st.pyplot(fig2)

        # Optional: Input feature chart
        st.subheader("📊 Input Feature Overview")
        st.bar_chart(input_data.T)

        # Optional: Map
        st.subheader("🌍 Location Map")
        st.map(input_data.rename(columns={"Latitude":"lat","Longitude":"lon"}))

    except Exception as e:
        st.error(f"Error: {e}")