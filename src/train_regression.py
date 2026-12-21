"""
Train the flight price regression model and track it with MLflow.

Usage:
    python src/train_regression.py

Steps:
    1. Load data/flights.csv
    2. Split 80/20
    3. Train a Decision Tree inside a Pipeline (one-hot encoding + model)
    4. Evaluate (R2, MAE, RMSE)
    5. Log params, metrics and the model to MLflow
    6. Save the model to models/flight_price_model.joblib (used by the Flask API)
"""
import os
import sys
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

# Paths are relative to the project root, so the script works from anywhere
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "flights.csv")
MODEL_PATH = os.path.join(ROOT, "models", "flight_price_model.joblib")
METRICS_PATH = os.path.join(ROOT, "models", "regression_metrics.json")

FEATURES = ["from", "to", "flightType", "agency"]
TARGET = "price"
PARAMS = {"max_depth": 20, "min_samples_leaf": 1, "random_state": 42}


def load_data(path=DATA_PATH):
    """Load the flights data and check that the needed columns exist."""
    if not os.path.exists(path):
        sys.exit(f"Data file not found: {path}")
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        sys.exit(f"Missing columns in data: {missing}")
    return df.dropna(subset=FEATURES + [TARGET])


def build_pipeline(params=PARAMS):
    """One-hot encode the categorical features, then fit a Decision Tree."""
    preprocess = ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="ignore"), FEATURES)])
    return Pipeline([("preprocess", preprocess), ("model", DecisionTreeRegressor(**params))])


def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    return {"r2": float(r2_score(y_test, pred)),
            "mae": float(mean_absolute_error(y_test, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred)))}


def log_to_mlflow(model, metrics, X_sample):
    """Log the run to MLflow. Skipped with a message if MLflow is not installed."""
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError:
        print("MLflow not installed - skipping tracking (pip install mlflow)")
        return

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///" + os.path.join(ROOT, "mlflow.db")))
    mlflow.set_experiment("flight-price-prediction")
    with mlflow.start_run(run_name="decision-tree"):
        mlflow.log_params(PARAMS)
        mlflow.log_param("features", ",".join(FEATURES))
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model", input_example=X_sample,
                                 skops_trusted_types=["sklearn.tree._tree.Tree"],
                                 registered_model_name="flight-price-model")
        print("Logged run to MLflow")


def main():
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = build_pipeline()
    model.fit(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)
    print("Metrics:", metrics)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print("Model saved to", MODEL_PATH)

    log_to_mlflow(model, metrics, X_test.head(3))
    return metrics


if __name__ == "__main__":
    main()
