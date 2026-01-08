"""
AutoML Model Training with PyCaret
"""

import os
import sys
import pandas as pd
from sklearn.datasets import load_iris
import mlflow
from pycaret.classification import setup, compare_models, save_model, pull

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MLFLOW_TRACKING_URI, EXPERIMENT_NAME, MODEL_NAME, DATA_DIR, TRAIN_DATA_PATH


def prepare_data():
    """
    Prepares Iris dataset for training.
    Saves data to CSV for later use.

    Returns:
        DataFrame: Prepared dataset
    """
    print("Loading Iris dataset...")
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['target'] = iris.target

    # Create data directory if it doesn't exist
    os.makedirs(DATA_DIR, exist_ok=True)

    # Save train data
    df.to_csv(TRAIN_DATA_PATH, index=False)
    print(f"Data saved to {TRAIN_DATA_PATH}")

    return df


def train_model(data_path=None, target_column='target', experiment_name=None):
    """
    Automatic model training using PyCaret.

    Args:
        data_path: Path to CSV file with training data (if None, uses Iris dataset)
        target_column: Name of target column
        experiment_name: MLflow experiment name

    Returns:
        tuple: (best_model, run_id) - Best model and its MLflow run ID
    """
    # Setup MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    if experiment_name is None:
        experiment_name = EXPERIMENT_NAME

    # Load data
    if data_path and os.path.exists(data_path):
        print(f"Loading data from {data_path}...")
        data = pd.read_csv(data_path)
    else:
        print("No data path provided, preparing Iris dataset...")
        data = prepare_data()

    print(f"\nDataset shape: {data.shape}")
    print(f"Target column: {target_column}")

    print("\nSetting up PyCaret...")
    # Setup PyCaret with MLflow logging
    clf = setup(
        data=data,
        target=target_column,
        session_id=42,
        log_experiment=True,  # Log to MLflow
        experiment_name=experiment_name,
        log_plots=True,  # Log visualizations
        verbose=False
    )

    print("\nComparing models...")
    # Compare multiple models and select the best one
    # PyCaret will automatically try: Logistic Regression, Random Forest,
    # XGBoost, LightGBM, and more
    best_model = compare_models(sort='Accuracy', n_select=1)

    # Get comparison results
    results = pull()
    print("\nModel Comparison Results (Top 5):")
    print(results.head())

    # Finalize model (train on full dataset)
    from pycaret.classification import finalize_model
    print("\nFinalizing model...")
    final_model = finalize_model(best_model)

    # Save model locally
    model_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'best_model')
    save_model(final_model, model_path)

    print(f"\nModel saved locally to {model_path}")

    # Get current MLflow run ID
    run = mlflow.active_run()
    run_id = run.info.run_id if run else None

    print(f"MLflow Run ID: {run_id}")
    print("\nTraining completed successfully!")

    return final_model, run_id


if __name__ == "__main__":
    # Train model
    best_model, run_id = train_model()

    print(f"\n{'='*50}")
    print("Next steps:")
    print(f"1. Run register_model.py to register this model in MLflow Registry")
    print(f"2. MLflow Run ID: {run_id}")
    print(f"{'='*50}")
