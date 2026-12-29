# Voyage Analytics — Flight Price MLOps

This project turns the original travel analysis notebook into a reproducible flight-price regression service. The original [notebook](Voyage_Analytics_Integrating_MLOps_in_Travelipynb.ipynb) and datasets remain available in the repository.

## Architecture

Flight CSV → validation → grouped train/validation/test split → preprocessing and model comparison → MLflow tracking and saved pipeline → Flask API → Streamlit. Airflow orchestrates the stages, Jenkins runs tests and builds the image, and Kubernetes hosts the API.

The notebook also explores hotels, users and recommendations. The deployed endpoint focuses on flight price estimation. The target is `price`. Features are origin, destination, flight type, agency, time and distance. Connected groups keep both trips and identical feature combinations within one split. The selected model minimizes validation RMSE. The test set is reserved for final evaluation.

## Run locally

Use Python 3.11 from the repository root. On Windows use `.venv\Scripts\python` in place of `python` after activation if needed.

```sh
python -m venv .venv
# Activate the environment for your shell, then
pip install -e .
python -m voyage.model validate
python -m voyage.model train
python -m voyage.model verify
pytest -q
flask --app voyage.api run --port 5000
```

In another terminal run `streamlit run src/voyage/ui.py`. Open http://localhost:8501. MLflow records runs in `mlruns` by default. Run `mlflow ui --backend-store-uri ./mlruns` to view them. Set `MLFLOW_TRACKING_URI` to use a tracking server. Model and metrics are written under `artifacts`.

## Docker and MLflow

```sh
docker compose up --build
```

Open the UI at http://localhost:8501, API health at http://localhost:5000/health and MLflow at http://localhost:5001. The training service completes before the API starts. To retrain, run `docker compose run --rm train` and restart the API to reload its cached model. Stop services with `docker compose down`.

## Airflow

```sh
docker compose -f compose.yaml -f compose.airflow.yaml up --build -d mlflow airflow
```

Open http://localhost:8080. The standalone command prints the generated login details in the Airflow logs. Enable and trigger `voyage_training`. Its tasks validate data, train and log the model, then verify the saved artifact. Inspect each task log and the corresponding MLflow run.

## Jenkins

Use a Linux Jenkins agent with Python 3.11, venv, pip and Docker available. Create a Pipeline job pointing at this repository and its `Jenkinsfile`. The stages install dependencies, run tests, train and verify, and build the image. The job archives metrics and publishes JUnit results. The pipeline builds an image locally and does not deploy it automatically.

## Kubernetes

```sh
docker build -t voyage-mlops:local .
# For kind, load the image into your cluster first
kind load docker-image voyage-mlops:local
kubectl apply -f k8s/voyage.yaml
kubectl rollout status deployment/voyage-api
kubectl port-forward service/voyage-api 5000:5000
```

The init container trains a model into a pod-local volume. Each replica trains independently. This example uses local MLflow storage inside the pod and is intended for demonstration. For persistent shared runs, configure a shared tracking server and durable model storage.

## API example

POST JSON to `/predict` with `from`, `to`, `flightType`, `agency`, `time` and `distance`. Numeric fields must be positive. Invalid requests return HTTP 400. The health endpoint returns HTTP 503 until the model is available.

```json
{"from":"Recife (PE)","to":"Florianopolis (SC)","flightType":"economic","agency":"CloudFy","time":2.0,"distance":700.0}
```

## Evidence and presentation

See [the final report](docs/REPORT.md) for the evaluation procedure and evidence checklist. Capture your own screenshots after running the stages and add their links to the report or the requested Google Doc. The generated metrics file contains the actual evaluation results for your run.

