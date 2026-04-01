from sklearn.datasets import fetch_california_housing
import pandas as pd
import os

def load_data():
    housing = fetch_california_housing()

    df = pd.DataFrame(housing.data, columns=housing.feature_names)
    df["price"] = housing.target

    os.makedirs("data/raw", exist_ok=True)
    df.to_csv("data/raw/housing.csv", index=False)

    return df