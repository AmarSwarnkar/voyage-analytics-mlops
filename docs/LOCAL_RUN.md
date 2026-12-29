# Local verification

The Windows Python 3.11 run validated 271,888 flight rows and passed four tests.

The first split produced R² 1.0. Inspection showed all 54,378 held-out rows had identical feature combinations in development data. The revised split keeps connected trips and identical feature combinations together.

The revised run selected Random Forest using validation RMSE. Its held-out results were MAE 78.79, RMSE 115.08 and R² 0.8958. The MLflow run ID was `635e278e7d444f6886b6312e89edbff5`. This run is stored locally in `mlruns`.

The saved pipeline passed the verification command. Flask, Streamlit and MLflow responded with HTTP 200. Docker, Kubernetes, Airflow and Jenkins were not run on this machine.

## Screenshots

- [Streamlit prediction](evidence/streamlit.png)
- [MLflow experiment](evidence/mlflow.png)
- [MLflow run metrics](evidence/mlflow-run.png)
- [Flask health response](evidence/api-health.png)

