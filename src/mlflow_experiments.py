"""
Compare several regression models in MLflow (one run per model).

Usage:
    python src/mlflow_experiments.py
    mlflow ui            # then open http://localhost:5000 (or use --port 5001 if the API uses 5000)
"""
import os
import sys

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.train_regression import FEATURES, TARGET, ROOT, build_pipeline, evaluate, load_data  # noqa: E402

EXPERIMENTS = {
    "linear-regression": (LinearRegression(), {}),
    "decision-tree": (DecisionTreeRegressor(max_depth=20, random_state=42), {"max_depth": 20}),
    "random-forest": (RandomForestRegressor(n_estimators=50, max_depth=20, n_jobs=-1, random_state=42),
                      {"n_estimators": 50, "max_depth": 20}),
}


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df[TARGET], test_size=0.2, random_state=42)

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///" + os.path.join(ROOT, "mlflow.db")))
    mlflow.set_experiment("flight-price-prediction")

    for run_name, (estimator, params) in EXPERIMENTS.items():
        with mlflow.start_run(run_name=run_name):
            model = build_pipeline()
            model.set_params(model=estimator)          # swap the model inside the same pipeline
            model.fit(X_train, y_train)
            metrics = evaluate(model, X_test, y_test)
            mlflow.log_param("model_type", run_name)
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"])
            print(run_name, metrics)


if __name__ == "__main__":
    main()
