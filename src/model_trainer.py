from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
import joblib
import os

def train_model(X_train, y_train):

    models = {
        "linear": LinearRegression(),
        "ridge": Ridge(),
        "lasso": Lasso(),
        "rf": RandomForestRegressor(),
        "gb": GradientBoostingRegressor()
    }

    param_grids = {

        "linear": {},

        "ridge": {
            "model__alpha": [0.01, 0.1, 1, 10]
        },

        "lasso": {
            "model__alpha": [0.001, 0.01, 0.1, 1]
        },

        "rf": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10],
            "model__min_samples_split": [2, 5]
        },

        "gb": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.01, 0.1],
            "model__max_depth": [3, 5]
        }
    }

    best_model = None
    best_score = -float("inf")
    best_model_name = ""

    for name, model in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", model)
        ])

        grid = GridSearchCV(
            pipeline,
            param_grids[name],
            cv=5,
            scoring="r2",
            n_jobs=-1,
            verbose=1
        )

        grid.fit(X_train, y_train)

        print(f"{name} best score:", grid.best_score_)
        print(f"{name} best params:", grid.best_params_)

        if grid.best_score_ > best_score:
            best_score = grid.best_score_
            best_model = grid.best_estimator_
            best_model_name = name

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/model.pkl")

    print("\n🔥 BEST MODEL:", best_model_name)
    print("🔥 BEST SCORE:", best_score)

    return best_model