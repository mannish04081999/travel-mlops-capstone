"""
Airflow DAG: retrain and redeploy the flight price model every week.

    check_data  ->  train_model  ->  evaluate_model  ->  deploy_model

Set the PROJECT_DIR environment variable (or Airflow Variable) to the repo path,
then copy or link this file into your Airflow dags/ folder.
"""
import os
import sys
from datetime import datetime, timedelta

import pandas as pd
from airflow import DAG

try:   # Airflow 3
    from airflow.providers.standard.operators.bash import BashOperator
    from airflow.providers.standard.operators.python import PythonOperator
except ImportError:   # Airflow 2
    from airflow.operators.bash import BashOperator
    from airflow.operators.python import PythonOperator

PROJECT_DIR = os.getenv("PROJECT_DIR", os.path.expanduser("~/travel-mlops-capstone"))
sys.path.append(PROJECT_DIR)

MIN_R2 = 0.90   # do not deploy a model worse than this
REQUIRED_COLUMNS = ["from", "to", "flightType", "agency", "price"]


def check_data():
    """Fail early if the data file is missing, has missing columns or empty values."""
    df = pd.read_csv(os.path.join(PROJECT_DIR, "data", "flights.csv"))
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("Data has missing values")
    print(f"Data OK: {len(df)} rows")


def train_model():
    """Train, save and log to MLflow. The returned metrics go to XCom."""
    from src.train_regression import main
    return main()


def evaluate_model(ti):
    """Read metrics from the train task and stop the DAG if the model is not good enough."""
    metrics = ti.xcom_pull(task_ids="train_model")
    print("Metrics:", metrics)
    if metrics["r2"] < MIN_R2:
        raise ValueError(f"R2 {metrics['r2']:.3f} is below {MIN_R2}; model will not be deployed")


default_args = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="flight_price_training_pipeline",
    description="Weekly retraining and deployment of the flight price model",
    default_args=default_args,
    start_date=datetime(2025, 1, 1),
    schedule="@weekly",
    catchup=False,
    tags=["travel", "regression"],
) as dag:

    t1 = PythonOperator(task_id="check_data", python_callable=check_data)
    t2 = PythonOperator(task_id="train_model", python_callable=train_model)
    t3 = PythonOperator(task_id="evaluate_model", python_callable=evaluate_model)
    t4 = BashOperator(
        task_id="deploy_model",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            "docker build -t $DOCKER_USER/flight-price-api:latest . && "
            "docker push $DOCKER_USER/flight-price-api:latest && "
            "kubectl set image deployment/flight-price-api flight-price-api=$DOCKER_USER/flight-price-api:latest && kubectl rollout restart deployment/flight-price-api"
        ),
    )

    t1 >> t2 >> t3 >> t4
