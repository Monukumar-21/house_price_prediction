from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

from src.feature_engineering import add_features

app = FastAPI()

# Load the trained model pipeline
model = joblib.load("models/model.pkl")

# Pydantic model for request validation
class HouseFeatures(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float

@app.get("/")
def read_root():
    return {"message": "House Price Prediction API"}

@app.post("/predict")
def predict(features: HouseFeatures):
    # Support both Pydantic v1 and v2 payload serialization.
    payload = features.model_dump() if hasattr(features, "model_dump") else features.dict()
    df = pd.DataFrame([payload])

    # Apply feature engineering used during training.
    model_input = add_features(df)

    if hasattr(model, "feature_names_in_"):
        required_columns = list(model.feature_names_in_)
        missing_columns = [col for col in required_columns if col not in model_input.columns]
        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required model columns: {missing_columns}",
            )
        model_input = model_input[required_columns]

    prediction = model.predict(model_input)
    return {"prediction": float(prediction[0])}