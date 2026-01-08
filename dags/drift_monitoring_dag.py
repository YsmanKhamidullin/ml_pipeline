"""
Airflow DAG for Data Drift Monitoring and Model Retraining
"""

import os
import sys
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.bash import BashOperator
from airflow.operators.dummy import DummyOperator

# Add project root to path
dag_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(dag_dir)
sys.path.append(project_root)

from scripts.data_drift import check_drift, calculate_psi
from config import PSI_THRESHOLD, TRAIN_DATA_PATH, CURRENT_DATA_PATH


def check_data_drift_task(**context):
    """
    Task 1: Check for data drift using PSI.

    Calls check_drift() and pushes result to XCom.
    """
    print("="*60)
    print("TASK: Checking for Data Drift")
    print("="*60)

    # Check drift
    drift_detected, psi_scores = check_drift(
        train_path=TRAIN_DATA_PATH,
        current_path=CURRENT_DATA_PATH,
        threshold=PSI_THRESHOLD
    )

    # Push results to XCom for next tasks
    context['task_instance'].xcom_push(key='drift_detected', value=drift_detected)
    context['task_instance'].xcom_push(key='psi_scores', value=psi_scores)

    print(f"\nDrift Detection Result: {drift_detected}")
    print(f"PSI Scores: {psi_scores}")

    return drift_detected


def decide_retraining_task(**context):
    """
    Task 2: Decision task - branch to retraining or skip based on drift detection.

    BranchPythonOperator that routes to either:
    - run_retraining_task if drift detected
    - skip_retraining_task if no drift
    """
    # Pull drift detection result from XCom
    drift_detected = context['task_instance'].xcom_pull(
        task_ids='check_data_drift',
        key='drift_detected'
    )

    print("="*60)
    print("TASK: Deciding on Retraining")
    print("="*60)
    print(f"Drift Detected: {drift_detected}")

    if drift_detected:
        print("\n→ Routing to: run_retraining")
        return 'run_retraining'
    else:
        print("\n→ Routing to: skip_retraining")
        return 'skip_retraining'


def skip_retraining_task(**context):
    """
    Task 3b: Skip task when no drift is detected.

    Just logs that drift was not detected and retraining is not needed.
    """
    print("="*60)
    print("TASK: Skip Retraining")
    print("="*60)

    psi_scores = context['task_instance'].xcom_pull(
        task_ids='check_data_drift',
        key='psi_scores'
    )

    print("\n✓ Drift not detected")
    print(f"PSI scores were within threshold ({PSI_THRESHOLD})")
    print(f"PSI Scores: {psi_scores}")
    print("\nNo retraining needed - current model remains in use")


# Default arguments for the DAG
default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# Define the DAG
dag = DAG(
    'drift_monitoring_and_retraining',
    default_args=default_args,
    description='Data drift monitoring and automated model retraining',
    schedule_interval='@daily',  # Run daily (can be changed to '0 0 * * *')
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=['ml', 'drift', 'monitoring', 'retraining'],
)

# Task 1: Check for data drift
check_drift = PythonOperator(
    task_id='check_data_drift',
    python_callable=check_data_drift_task,
    provide_context=True,
    dag=dag,
)

# Task 2: Decide whether to retrain (branch operator)
decide_retraining = BranchPythonOperator(
    task_id='decide_retraining',
    python_callable=decide_retraining_task,
    provide_context=True,
    dag=dag,
)

# Task 3a: Run retraining if drift detected
run_retraining = BashOperator(
    task_id='run_retraining',
    bash_command=f'cd {project_root} && python scripts/train_pycaret.py && python scripts/register_model.py',
    trigger_rule='none_failed',  # Run if previous tasks didn't fail
    dag=dag,
)

# Task 3b: Skip retraining if no drift
skip_retraining = PythonOperator(
    task_id='skip_retraining',
    python_callable=skip_retraining_task,
    provide_context=True,
    dag=dag,
)

# Task 4: End task (joins both branches)
end = DummyOperator(
    task_id='end',
    trigger_rule='none_failed_min_one_success',  # Succeeds if at least one upstream succeeded
    dag=dag,
)

# Define task dependencies
# Graph: check → decide → [retraining | skip] → end
check_drift >> decide_retraining
decide_retraining >> [run_retraining, skip_retraining]
[run_retraining, skip_retraining] >> end
