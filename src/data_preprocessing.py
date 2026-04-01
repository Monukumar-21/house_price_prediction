from sklearn.model_selection import train_test_split
from src.feature_engineering import add_features

def preprocess_data(df):

    df = add_features(df)

    X = df.drop("price", axis=1)
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test