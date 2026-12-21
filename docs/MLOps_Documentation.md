# Travel MLOps Capstone – MLOps Workflow Documentation

**Project:** Flight Price Prediction (regression), Gender Classification, Hotel Recommendation
**GitHub:** https://github.com/mannish04081999/travel-mlops-capstone

> Copy this into a Google Doc and replace every **[SCREENSHOT: ...]** line with your own screenshot.

---

## Overall workflow

```
flights.csv → Notebook (EDA + model) → train_regression.py → model.joblib
     → Flask API → Docker image → Kubernetes (2–5 pods)
     ↑ Airflow (weekly retrain)   ↑ Jenkins (CI/CD on every push)   ↑ MLflow (tracking + registry)
```

---

## 1. REST API (Flask)

**Goal:** serve the flight price model for real-time predictions.

**Workflow**
1. `src/train_regression.py` trains a scikit-learn Pipeline (one-hot encoder + Decision Tree) and saves it as `models/flight_price_model.joblib`.
2. `api/app.py` loads the model **once** at start-up.
3. A client sends a POST request with JSON to `/predict`.
4. The API validates every field (missing fields, unknown cities, same origin and destination → HTTP 400 with a message).
5. Valid input is turned into a DataFrame, the pipeline encodes it and predicts the price.
6. The API returns JSON: `{"predicted_price": 1434.38}`.

**Endpoints:** `GET /health`, `POST /predict`, `POST /predict_gender`

**Run and test**
```bash
python api/app.py
curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" \
  -d '{"from":"Recife (PE)","to":"Florianopolis (SC)","flightType":"firstClass","agency":"FlyingDrops"}'
```

[SCREENSHOT: terminal showing the Flask server running]
[SCREENSHOT: curl or Postman request and JSON response]
[SCREENSHOT: error response for an invalid city]

---

## 2. Streamlit App

**Goal:** give users an interactive view of hotel recommendations and travel insights.

**Workflow**
1. The app loads `models/hotel_recommender.joblib` (user × hotel matrix, hotel similarity, hotel info) with caching.
2. **Tab 1 – Recommendations:** pick a user, set a budget and number of suggestions → the app shows recommended hotels and the user's past stays.
3. **Tab 2 – Insights:** key metrics, bookings per hotel, price per hotel, monthly trend and the hotel similarity heatmap.
4. **Tab 3 – Flight price:** the user picks a route, class and agency; the app calls the Flask API `/predict` and shows the price.

**Run:** `streamlit run streamlit_app/app.py`

[SCREENSHOT: Recommendations tab]
[SCREENSHOT: Insights tab]
[SCREENSHOT: Flight price tab with a prediction]

---

## 3. Docker Deployment

**Goal:** package the API and its exact dependencies so it runs the same everywhere.

**Workflow (Dockerfile)**
1. Start from `python:3.12-slim`.
2. Copy `requirements.txt` and install packages (cached layer).
3. Copy only `api/`, `src/` and the model files (`.dockerignore` excludes data and notebooks to keep the image small).
4. Expose port 5000, add a `HEALTHCHECK` on `/health`.
5. Start with **Gunicorn** (production server, 2 workers).

**Commands**
```bash
docker build -t <user>/flight-price-api:latest .
docker run -d -p 5000:5000 --name flight-api <user>/flight-price-api:latest
docker ps
docker push <user>/flight-price-api:latest
```

[SCREENSHOT: docker build output]
[SCREENSHOT: docker ps showing the container as healthy]
[SCREENSHOT: prediction from the container]
[SCREENSHOT: image on Docker Hub]

---

## 4. Kubernetes Deployment

**Goal:** run several copies of the API, restart failures and scale with load.

**Workflow (`k8s/deployment.yml`)**
1. **Deployment:** 2 replicas of the Docker image, with CPU/memory requests and limits.
2. **Readiness probe:** traffic goes to a pod only after `/health` answers.
3. **Liveness probe:** Kubernetes restarts a pod that stops answering.
4. **Service (NodePort 30007):** one stable address that load-balances across pods.
5. **HorizontalPodAutoscaler:** scales from 2 to 5 pods when average CPU passes 70%.

**Commands**
```bash
kubectl apply -f k8s/deployment.yml
kubectl get pods,svc,hpa
minikube service flight-price-service --url
kubectl scale deployment flight-price-api --replicas=4      # manual scaling demo
```

[SCREENSHOT: kubectl get pods (2 Running)]
[SCREENSHOT: kubectl get svc and hpa]
[SCREENSHOT: prediction through the service URL]

---

## 5. Scheduling in Airflow

**Goal:** retrain and redeploy the model automatically every week.

**DAG:** `flight_price_training_pipeline` (`airflow/dags/flight_price_dag.py`), schedule `@weekly`, 1 retry.

| Task | What it does |
|---|---|
| `check_data` | Fails if `flights.csv` is missing, lacks columns or has nulls |
| `train_model` | Runs `train_regression.py`; metrics are passed via XCom; run is logged to MLflow |
| `evaluate_model` | Stops the DAG if R² < 0.90 (a bad model is never deployed) |
| `deploy_model` | Builds and pushes the Docker image, then `kubectl rollout restart` |

[SCREENSHOT: DAG list in the Airflow UI]
[SCREENSHOT: Graph view with all 4 tasks green]
[SCREENSHOT: log of train_model showing metrics]

---

## 6. CI/CD Pipeline (Jenkins)

**Goal:** every code change is tested and deployed the same way, automatically.

**Stages (`Jenkinsfile`)**
1. **Checkout** – pull the latest code from GitHub.
2. **Install dependencies** – in a virtual environment.
3. **Train model** – run the training scripts.
4. **Test** – `pytest` runs 6 API tests (health, valid prediction, batch prediction, missing field, invalid city, gender). A failing test stops the pipeline.
5. **Build Docker image** – tagged with the build number and `latest`.
6. **Push Docker image** – to Docker Hub using the `dockerhub-creds` credential.
7. **Deploy to Kubernetes** – `kubectl apply`, `kubectl set image`, then wait for `rollout status`.

If any stage fails, the running version in Kubernetes is not changed.

[SCREENSHOT: Jenkins pipeline stage view, all green]
[SCREENSHOT: Test stage console output]
[SCREENSHOT: Deploy stage console output]

---

## 7. MLflow Tracking

**Goal:** record every experiment and manage model versions.

**Workflow**
1. `src/mlflow_experiments.py` logs three runs in the experiment `flight-price-prediction`: Linear Regression, Decision Tree and Random Forest, each with parameters, metrics (R², MAE, RMSE) and the model.
2. `src/train_regression.py` logs every production training run and registers it as **flight-price-model** in the Model Registry, creating version 1, 2, 3...
3. Runs can be compared side by side in the MLflow UI to pick the best model, and an older version can be restored if a new one is worse.

**Commands**
```bash
python src/mlflow_experiments.py
mlflow ui --port 5001
```

[SCREENSHOT: experiment list with 3 runs]
[SCREENSHOT: run comparison chart (MAE / R²)]
[SCREENSHOT: registered model versions]
