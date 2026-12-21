# Video Script – Travel MLOps Capstone (about 20 minutes)

**How to use:** read the lines in normal text. Lines in **[SHOW: ...]** tell you what to put on screen. Speak slowly; each section has a target time. Total is about 20 minutes (minimum 15, maximum 25). If you run short, spend more time on the live demos; if you run long, shorten Section 6.

---

## 1. Introduction (2 min)

**[SHOW: Title slide – "Travel MLOps Capstone: Flight Price Prediction System", your name]**

Hello everyone, my name is ______. In this video I will explain my capstone project: an end-to-end machine learning system for the travel and tourism industry.

This is not only a model in a notebook. It is a complete production system. It takes travel data, trains models, serves predictions through an API, runs in containers, scales automatically, retrains itself on a schedule, and keeps a record of every model version.

**[SHOW: slide with three boxes – Price Prediction, Gender Classification, Hotel Recommendation]**

The system solves three business problems:
- First, **flight price prediction**, a regression model. This is the main focus of this video.
- Second, **gender classification** of users.
- Third, **hotel recommendation** for users.

**[SHOW: tech stack slide with logos]**

My tech stack is: **Python** and scikit-learn for the models, **Flask** for the REST API, **Docker** for packaging, **Kubernetes** for scalable deployment, **Apache Airflow** for scheduling, **Jenkins** for CI/CD, **MLflow** for experiment tracking, and **Streamlit** for the web app.

**[SHOW: architecture diagram from the README / docs]**

Here is the full picture. Data goes into the training script, which produces a model file. The Flask API serves that model. Docker packages the API, Kubernetes runs and scales it, Airflow retrains it every week, Jenkins tests and deploys every code change, and MLflow tracks every run. I will now go through each part step by step.

---

## 2. Problem Understanding (2 min)

**[SHOW: slide "Why ML for travel?"]**

Why use machine learning in travel? A travel company handles thousands of bookings every day. Customers want to know the price quickly, and they want suggestions that fit them. Doing this by hand is impossible at that scale. A machine learning model can learn the pricing pattern from past bookings and give an instant estimate for any new request.

Our system handles four core business tasks:
- **Prediction** – estimate the flight price.
- **Classification** – estimate a user's gender for reporting when it is not declared.
- **Recommendation** – suggest hotels a user is likely to book.
- **Automation** – retrain, test and deploy without manual work.

**[SHOW: slide "Notebook vs Production"]**

Why is a notebook alone not enough? A notebook is great for exploring data and training a model. But a notebook cannot answer a customer request at 2 a.m. It cannot handle a thousand users at the same time. It does not retrain itself when new data arrives. And if someone changes the code, nothing checks that it still works.

Productionization solves this. The API makes the model available to any application. Docker makes it run the same everywhere. Kubernetes keeps it running and scales it. Airflow and Jenkins automate retraining and deployment. MLflow gives us a history of every model. This turns a model into a real business system.

---

## 3. Data Understanding & Use Case Mapping (2.5 min)

**[SHOW: notebook – the three dataframes with .head()]**

We have three datasets.

The **users** dataset has 1,340 users with code, company, name, gender and age.

The **flights** dataset is the biggest, with about 272,000 flight bookings. Each row has a travel code, user code, origin, destination, flight type, price, flight time, distance, agency and date.

The **hotels** dataset has about 40,500 hotel stays with the travel code, user code, hotel name, city, number of days, price per day, total price and date.

**[SHOW: diagram – users.code ← userCode → flights / hotels, travelCode linking flight and hotel]**

How do they connect? The **userCode** in flights and hotels links to the **code** in users, so we know who travelled. The **travelCode** links a flight and a hotel from the same trip.

**[SHOW: table – dataset → use case]**

Each dataset supports one use case:
- Flights → price prediction.
- Users → gender classification.
- Hotels, with users → hotel recommendation.

**[SHOW: a few EDA charts from notebook 1 – price by flight type, distance vs price, bookings per month]**

Some key findings from the flights data. The data is clean: no missing values and no duplicates. Flight type is the strongest price driver: economic averages about 658, premium about 920 and first class about 1,180. Price grows with distance. Distance and flight time are almost 100 percent correlated, so they carry the same information. And one business warning: bookings peaked in 2020 and have fallen steadily since then.

I also ran three hypothesis tests. ANOVA confirmed that flight type changes price. A Pearson test confirmed price is correlated with distance. And a t-test showed that men and women pay almost the same; the difference is only about 4, so gender is not useful for price.

---

## 4. Model Development & Serving Design (4 min)

**[SHOW: notebook – feature selection cell]**

Now the regression model. For features I selected four columns: **from**, **to**, **flightType** and **agency**. I dropped distance and time because every route always has the same distance and time, so the route already contains that information. This also makes the API simple: a user only sends four values.

These are categorical columns, so I used **one-hot encoding**. Importantly, I put the encoder and the model together inside one scikit-learn **Pipeline**. This means the exact same preprocessing runs during training and inside the API, so there is no mismatch.

**[SHOW: model comparison table in the notebook]**

I split the data 80/20 and trained three models:
- **Linear Regression** as a baseline: R-squared about 0.64. It is weak because it cannot learn the combination of origin and destination.
- **Decision Tree**, tuned with GridSearchCV and 5-fold cross-validation: R-squared about 1.0.
- **Random Forest**, tuned with RandomizedSearchCV: also about 1.0.

Why is the tree almost perfect? Because in this dataset each combination of route, class and agency has one fixed fare. A tree learns that table exactly. I chose the **Decision Tree** as the final model because it is as accurate as the Random Forest, but much smaller and faster, which is better for an API. My main metric is **MAE**, the average error in money, because business people understand it easily.

I want to be honest here: real airline prices also depend on demand, season and how early you book. In a real project we would need those features.

**[SHOW: feature importance chart]**

The feature importance chart shows flight type is the most important feature, which matches our EDA.

**[SHOW: api/app.py in the code editor]**

Now, how is the model served? I built a REST API with **Flask**. When the API starts, it loads the saved model file once. It has three endpoints: **/health** to check the API is alive, **/predict** for flight price, and **/predict_gender** for the classification model.

**[SHOW: request-response diagram: client → JSON → validate → DataFrame → pipeline → JSON]**

Here is the request-response flow for real-time inference:
1. The client sends a POST request with JSON, for example from Recife to Florianopolis, first class, FlyingDrops.
2. The API validates the input: are all four fields there? Is the city known? Are origin and destination different? If not, it returns a 400 error with a clear message.
3. Valid input is turned into a pandas DataFrame.
4. The pipeline encodes it and predicts the price.
5. The API returns JSON with the predicted price.

**[SHOW: LIVE DEMO – run `python api/app.py`, then curl or Postman: one valid request, one with an invalid city]**

Let me show it live. Here is a valid request… and the predicted price comes back instantly. And here I send a wrong city… and the API returns a clear error instead of crashing.

---

## 5. MLOps Pipeline & Deployment (5 min)

### Docker (1 min)

**[SHOW: Dockerfile]**

First, **Docker**. Docker packages the API with the exact Python version and libraries it needs, so it runs the same on my laptop, on a server or in the cloud.

My Dockerfile starts from a small Python image, installs the requirements first so that layer is cached, then copies only the API code and model files. A dockerignore file keeps the large data and notebooks out of the image. There is a health check on the /health endpoint, and the API runs with **Gunicorn**, which is a production web server, not the Flask development server.

**[SHOW: `docker build`, `docker run -p 5000:5000`, `docker ps`, a prediction]**

I build the image, run it, and the prediction works from inside the container.

### Kubernetes (1 min)

**[SHOW: k8s/deployment.yml]**

Next, **Kubernetes**. One container is not enough for real traffic, and if it crashes, the service is down. Kubernetes solves this.

My deployment file has three parts:
- A **Deployment** that runs two copies, called pods, of the API. A **readiness probe** sends traffic only to pods that are ready, and a **liveness probe** restarts a pod that stops answering.
- A **Service** that gives one stable address and spreads requests across the pods.
- A **Horizontal Pod Autoscaler** that adds pods, up to five, when CPU usage goes above 70 percent.

**[SHOW: `kubectl apply`, `kubectl get pods,svc,hpa`, prediction through the service URL]**

Here are the two pods running, and a prediction through the Kubernetes service.

### Jenkins (1 min)

**[SHOW: Jenkinsfile, then the Jenkins stage view]**

Third, **Jenkins** for CI/CD. Every time I push code to GitHub, Jenkins runs the pipeline: checkout the code, install dependencies, train the model, run the tests, build the Docker image, push it to Docker Hub, and deploy it to Kubernetes.

The test stage is important. I wrote six pytest tests for the API, for example a valid prediction, a batch prediction, a missing field and an invalid city. If any test fails, the pipeline stops and the running version is not touched. So a bug never reaches users.

### Airflow (1 min)

**[SHOW: flight_price_dag.py, then the Airflow graph view]**

Fourth, **Apache Airflow** for workflow orchestration. Jenkins reacts to code changes; Airflow reacts to time. My DAG runs every week and has four tasks:
1. **check_data** – stops if the data is missing or has empty values.
2. **train_model** – retrains the model on the latest data and logs it to MLflow.
3. **evaluate_model** – checks the R-squared. If it is below 0.90, the DAG stops, so a bad model is never deployed.
4. **deploy_model** – builds and pushes a new image and restarts the Kubernetes deployment.

### MLflow (1 min)

**[SHOW: MLflow UI – experiment with 3 runs, comparison chart, registered model versions]**

Finally, **MLflow** for experiment tracking and version management. Every training run logs its parameters, its metrics – R-squared, MAE and RMSE – and the model itself. Here you can see Linear Regression, Decision Tree and Random Forest side by side, which makes choosing the best model easy.

The training script also registers each new model in the **MLflow Model Registry** as flight-price-model, version 1, 2, 3 and so on. If a new version performs worse, we can roll back to an older one.

---

## 6. Recommendation Layer, App Interface & Monitoring (2 min)

**[SHOW: notebook 3 – hotel similarity heatmap and hit rate chart]**

Now briefly the other two models.

The **hotel recommender** uses **item-based collaborative filtering**. I build a table of how many times each user stayed at each hotel. Two hotels are similar if the same people stay at both. A user's recommendations are the hotels most similar to the ones they already like. New users get the most popular hotels.

I tested it by hiding each user's last stay and checking if it appears in the top 3 suggestions. It scores about 36 percent, compared with 33 percent for random guessing. Honestly, that is a small lift: users in this data spread their stays almost evenly across all nine hotels, so there is not much pattern to learn.

The **gender classifier** uses the first name, split into small letter pieces, with a Random Forest. It reaches about 91 percent accuracy. It should only be used for overall statistics, not to treat any customer differently.

**[SHOW: LIVE DEMO – Streamlit app, all three tabs]**

I chose **Streamlit** because it turns Python code into a web app very quickly, with no front-end coding. In the first tab, I select a user and a budget and see recommended hotels and their past stays. The second tab shows business insights like bookings per hotel and the monthly trend. The third tab calls the Flask API to predict a flight price, which shows the ML models integrated into one user experience.

**[SHOW: slide "Monitoring"]**

How can the models be monitored and improved? The /health endpoint and Kubernetes probes monitor the service. MLflow lets us compare every retrained model with previous versions. The Airflow evaluation step acts as a quality gate. As a next step, I would track the live prediction errors and data drift and trigger retraining automatically.

---

## 7. Reliability, Challenges & Optimization (1.5 min)

**[SHOW: slide with three columns – Challenges / Optimizations / Reliability]**

Challenges I faced:
- **Multiple datasets** – I had to understand how userCode and travelCode connect the three tables.
- **API design** – deciding which inputs a user should send, and validating them so the API never crashes.
- **Deployment complexity** – making sure the scikit-learn version is the same in training and in Docker, otherwise the model file does not load. I solved this by pinning versions in requirements.txt.
- **Workflow integration** – making Airflow, Jenkins, Docker and Kubernetes work together.

Optimizations I made:
- **Better feature selection** – four simple features instead of all columns.
- **Cleaner pipeline structure** – preprocessing inside one scikit-learn Pipeline, and separate folders for models, API, Docker, Kubernetes and DAGs.
- **Scalable deployment** – Gunicorn workers, Kubernetes replicas and autoscaling.

Reliability:
- **Version control** – all code in Git, all models versioned in MLflow.
- **Repeatability** – fixed random seeds and pinned library versions.
- **Maintainability** – small, commented scripts, automated tests and a clear README.

---

## 8. Learnings & Future Improvements (1.5 min)

**[SHOW: slide "What I learned"]**

My biggest learning is that **training a model is only a small part of a production ML system**. Training answers "is the model accurate?" Deploying a system answers many more questions: Can users reach it? Does it handle bad input? Does it survive a crash? Does it scale? Who retrains it? How do we know which version is running? MLOps tools answer each of these.

**[SHOW: slide "Future improvements"]**

Future improvements:
- **Model monitoring** for data drift and prediction drift.
- **Retraining pipelines** triggered by drift, not only by a fixed schedule.
- **Authentication** for the API, using API keys or tokens.
- **Better recommendations** using flight destination, budget and company.
- **Cloud deployment** on a managed Kubernetes service like AWS EKS or Google GKE, with a shared MLflow server.

**[SHOW: GitHub repo page]**

All the code, notebooks and documentation are in my GitHub repository. Thank you for watching.

---

### Recording checklist
- [ ] Flask API running before recording (`python api/app.py`)
- [ ] Docker image built; minikube running with pods ready
- [ ] Jenkins job already run once (green stage view)
- [ ] Airflow DAG already run once (green graph view)
- [ ] MLflow UI open with 3 runs (`mlflow ui --port 5001`)
- [ ] Streamlit app open (`streamlit run streamlit_app/app.py`)
