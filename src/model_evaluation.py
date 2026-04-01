from sklearn.metrics import r2_score, mean_squared_error

def evaluate_model(model, X_test, y_test):

    preds = model.predict(X_test)

    return {
        "r2_score": r2_score(y_test, preds),
        "mse": mean_squared_error(y_test, preds)
    }