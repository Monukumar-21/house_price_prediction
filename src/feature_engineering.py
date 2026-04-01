import pandas as pd

def add_features(df: pd.DataFrame):
    df = df.copy()

    df["rooms_per_household"] = df["AveRooms"] / df["HouseAge"]
    df["bedrooms_per_room"] = df["AveBedrms"] / df["AveRooms"]
    df["population_per_household"] = df["Population"] / df["HouseAge"]

    return df