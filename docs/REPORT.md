# Voyage Analytics — Final report

## Objective and scope

Estimate a flight booking's price from route, flight type, agency, duration and distance. The source repository contains flight, hotel and user records and an exploratory notebook. The serving workflow uses the flight table. Hotel and demographic analysis remain in the notebook.

## Method

The training command validates required columns, removes exact duplicates and excludes records without a usable target. Connected groups keep both trips and identical feature combinations separate across development and test sets. A second grouped split selects between Ridge and Random Forest using validation RMSE. The selected pipeline is refit on development data and evaluated on the held-out test set. Numeric values are imputed and scaled. Categorical values are imputed and one-hot encoded with unknown-category handling.

## Results

Run training and inspect `artifacts/metrics.json` for validation MAE, RMSE and R², the selected model, and held-out test metrics. The MLflow run stores parameters, metrics, the pipeline and the metrics artifact. Results are generated at execution time and should be reported with the run ID.

## Delivery

Flask exposes health and prediction endpoints. Streamlit submits inputs to the API. Airflow runs validation, training and artifact verification in order. Jenkins runs tests, trains the model and builds the Docker image. Kubernetes demonstrates deployment with a readiness probe and an init container that trains the model.

## Evidence checklist

Capture these screens from a successful run and insert them into the submission Google Doc.

1. Data validation command and row count.
2. MLflow experiment list and a run showing parameters, metrics and model artifact.
3. Airflow DAG graph and successful task logs.
4. Jenkins stage view and test results.
5. Docker Compose service status and running containers.
6. Flask health and prediction responses.
7. Streamlit input form and prediction.
8. Kubernetes deployment, pods and service status.

Record the run date and environment alongside each screenshot. Include the repository link and set the Google Doc sharing permissions so the reviewer can view it.

## Limitations

The evaluation is grouped by trip, and does not measure performance on future dates. Prices may change over time. The Kubernetes example trains per pod and uses ephemeral storage. Before production use, evaluate a chronological split, use shared model storage and establish monitoring.

