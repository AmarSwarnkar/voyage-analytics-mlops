"""Manually triggered Airflow workflow for reproducible model training."""
from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(dag_id="voyage_training", start_date=datetime(2025, 1, 1),
         schedule=None, catchup=False, tags=["voyage", "mlops"]) as dag:
    validate = BashOperator(task_id="validate_data", bash_command="cd /opt/voyage && /opt/airflow/voyage-venv/bin/python -m voyage.model validate")
    train = BashOperator(task_id="train_and_log", bash_command="cd /opt/voyage && /opt/airflow/voyage-venv/bin/python -m voyage.model train")
    verify = BashOperator(task_id="verify_artifact", bash_command="cd /opt/voyage && /opt/airflow/voyage-venv/bin/python -m voyage.model verify")
    validate >> train >> verify
