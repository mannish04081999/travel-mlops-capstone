# ✈️ Travel MLOps Capstone

An end-to-end machine learning system for the travel and tourism domain. It uses three connected datasets (users, flights, hotels) to:

1. **Predict flight prices** (regression), served in real time through a **Flask REST API**
2. **Classify user gender** from the first name (classification)
3. **Recommend hotels** to users (collaborative filtering), shown in a **Streamlit** app

The flight price model is taken through the full MLOps lifecycle: **Docker** → **Kubernetes** → **Apache Airflow** → **Jenkins CI/CD** → **MLflow** tracking.

---

## Project structure

```
travel-mlops-capstone/
├── data/                     # flights.csv, hotels.csv, users.csv
├── notebooks/                # Colab notebooks (project template)
│   ├── 1_Flight_Price_Regression.ipynb
│   ├── 2_Gender_Classification.ipynb
│   └── 3_Hotel_Recommendation.ipynb
├── src/                      # training scripts
│   ├── train_regression.py       # trains + logs to MLflow + saves model
│   ├── train_classification.py
│   ├── train_recommender.py
│   └── mlflow_experiments.py     # compares 3 regression models in MLflow
├── models/                   # saved .joblib models
├── api/app.py                # Flask REST API
├── streamlit_app/app.py      # Streamlit web app
├── tests/test_api.py         # API tests (run by Jenkins)
├── airflow/dags/flight_price_dag.py
├── k8s/deployment.yml        # Deployment + Service + Autoscaler
├── Dockerfile
├── Jenkinsfile
├── requirements.txt          # API packages (used in Docker)
├── requirements-dev.txt      # all packages
└── docs/MLOps_Documentation.md
```

## Datasets

| Dataset | Rows | Key columns | Used for |
|---|---|---|---|
| users.csv | 1,340 | code, company, name, gender, age | Gender classification |
| flights.csv | 271,888 | travelCode, userCode, from, to, flightType, agency, price | Price regression |
| hotels.csv | 40,552 | travelCode, userCode, name, place, days, price | Hotel recommendation |

`userCode` links flights and hotels to `users.code`. `travelCode` links a flight and a hotel from the same trip.

## Results

| Task | Final model | Result |
|---|---|---|
| Flight price | Decision Tree (one-hot features: from, to, flightType, agency) | R² ≈ 1.00, MAE ≈ 0 (Linear Regression baseline R² ≈ 0.64) |
| Gender | TF-IDF character n-grams + Random Forest | Accuracy ≈ 91%, F1 ≈ 0.91 |
| Hotels | Item-based collaborative filtering | Hit Rate@3 ≈ 36% (random = 33%, popularity = 35%) |

> The near-perfect price score is because this dataset uses fixed fares per route, class and agency. The modest recommender lift is because users spread their stays almost evenly across the 9 hotels. Both points are discussed in the notebooks.

## How to run

```bash
pip install -r requirements-dev.txt

# 1. Train the models (saved in models/)
python src/train_regression.py
python src/train_classification.py
python src/train_recommender.py

# 2. Start the API
python api/app.py

# 3. Test a prediction
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"from": "Recife (PE)", "to": "Florianopolis (SC)", "flightType": "firstClass", "agency": "FlyingDrops"}'

# 4. Start the Streamlit app (in a second terminal)
streamlit run streamlit_app/app.py

# 5. Run tests
pytest -v
```

## API reference

| Method | Endpoint | Body | Response |
|---|---|---|---|
| GET | `/health` | – | `{"status": "ok", "price_model_loaded": true, ...}` |
| POST | `/predict` | `{"from", "to", "flightType", "agency"}` or a list of them | `{"predicted_price": 1434.38}` |
| POST | `/predict_gender` | `{"name": "Maria Silva"}` | `{"predicted_gender": "female", "confidence": 0.9}` |

Invalid input returns HTTP 400 with a clear error message.

## Docker

```bash
docker build -t amanmanish/flight-price-api:latest .
docker run -p 5000:5000 amanmanish/flight-price-api:latest
```

## Kubernetes

```bash
docker push amanmanish/flight-price-api:latest
kubectl apply -f k8s/deployment.yml
kubectl get pods,svc,hpa
minikube service flight-price-service --url      # if using minikube
```

## Airflow

Copy `airflow/dags/flight_price_dag.py` into your Airflow `dags/` folder and set `PROJECT_DIR` to this repo. The DAG `flight_price_training_pipeline` runs weekly:
`check_data → train_model → evaluate_model (R² ≥ 0.90) → deploy_model`.

## Jenkins

Create a Pipeline job pointing to this repo (uses the `Jenkinsfile`) and add a Docker Hub credential with id `dockerhub-creds`. Stages: Checkout → Install → Train → Test → Build image → Push image → Deploy to Kubernetes.

## MLflow

```bash
python src/mlflow_experiments.py     # logs Linear Regression, Decision Tree, Random Forest
mlflow ui --port 5001                # open http://localhost:5001
```

`train_regression.py` also registers each new version as **flight-price-model** in the MLflow Model Registry.

## Future improvements

- Model monitoring (data drift and prediction drift)
- Retraining triggered by drift instead of a fixed schedule
- API authentication (API keys or OAuth)
- Better recommendations using flight destination, budget and company
- Cloud deployment (AWS EKS / GCP GKE) with a managed MLflow server
