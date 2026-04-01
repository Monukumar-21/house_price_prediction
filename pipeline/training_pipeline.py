from src.data_ingestion import load_data
from src.data_preprocessing import preprocess_data
from src.model_trainer import train_model
from src.model_evaluation import evaluate_model

def run_pipeline():

    df = load_data()

    X_train, X_test, y_train, y_test = preprocess_data(df)

    model = train_model(X_train, y_train)

    metrics = evaluate_model(model, X_test, y_test)

    print("\nFinal Metrics:", metrics)