# House Price Prediction

End-to-end machine learning project for California house price prediction using scikit-learn, FastAPI, and Streamlit.

## Features

- Automated data ingestion from California Housing dataset
- Feature engineering pipeline
- Multiple regression models with hyperparameter tuning
- Best model export to `models/model.pkl`
- FastAPI prediction service
- Streamlit UI with SHAP-based explainability

## Project Structure

```
.
├── app/
│   ├── main.py
│   └── streamlit_app.py
├── data/
│   └── raw/
├── models/
│   └── model.pkl
├── notebooks/
│   └── EDA.ipynb
├── pipeline/
│   └── training_pipeline.py
├── src/
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_trainer.py
│   └── model_evaluation.py
├── train.py
├── requirements.txt
├── Dockerfile
└── README.md
```

## Prerequisites

- Python 3.10+
- pip or uv

## Setup

### Option 1: uv (recommended)

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Option 2: pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train the Model

```bash
python train.py
```

After training:

- raw dataset is saved to `data/raw/housing.csv`
- best trained pipeline is saved to `models/model.pkl`

## Run FastAPI Service

```bash
uvicorn app.main:app --reload
```

API will be available at:

- `http://127.0.0.1:8000`
- Swagger docs: `http://127.0.0.1:8000/docs`

## API Example

### Request

```json
{
  "MedInc": 8.3,
  "HouseAge": 41,
  "AveRooms": 6.9,
  "AveBedrms": 1.0,
  "Population": 322,
  "AveOccup": 2.5,
  "Latitude": 37.88,
  "Longitude": -122.23
}
```

### cURL test

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"MedInc":8.3,"HouseAge":41,"AveRooms":6.9,"AveBedrms":1.0,"Population":322,"AveOccup":2.5,"Latitude":37.88,"Longitude":-122.23}'
```

## Run Streamlit App

Start the API first, then in a new terminal (same environment):

```bash
streamlit run app/streamlit_app.py
```

Streamlit URL:

- `http://localhost:8501`

## Docker

Build image:

```bash
docker build -t house-price-prediction .
```

Run container:

```bash
docker run --rm -p 8000:8000 house-price-prediction
```

Note: Ensure `models/model.pkl` exists before starting the API (run `python train.py` first).

## Troubleshooting

- If API startup fails with model file error, run `python train.py` first.
- If Streamlit cannot predict, confirm FastAPI is running on `127.0.0.1:8000`.
- If package imports fail, reinstall dependencies in the active environment.
