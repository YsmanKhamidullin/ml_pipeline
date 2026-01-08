"""
MLflow Model Registry Management
"""

import os
import sys
import mlflow
from mlflow.tracking import MlflowClient

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MLFLOW_TRACKING_URI, MODEL_NAME, EXPERIMENT_NAME


def register_model(model_name=None, run_id=None):
    """
    Registers model in MLflow Model Registry.

    Args:
        model_name: Name for the registered model (default: from config)
        run_id: MLflow run ID (if None, takes the latest successful run)

    Returns:
        dict: Registration info with model name and version
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    if model_name is None:
        model_name = MODEL_NAME

    # If run_id not provided, get the latest run
    if run_id is None:
        print("No run_id provided, searching for latest run...")

        # Get experiment
        experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
        if experiment is None:
            raise ValueError(f"Experiment '{EXPERIMENT_NAME}' not found")

        # Search for runs
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=1
        )

        if len(runs) == 0:
            raise ValueError("No runs found in experiment")

        run_id = runs.iloc[0].run_id
        print(f"Using latest run: {run_id}")

    # Register model
    print(f"\nRegistering model '{model_name}' from run {run_id}...")

    model_uri = f"runs:/{run_id}/model"

    try:
        result = mlflow.register_model(model_uri, model_name)
        version = result.version
        print(f"Model registered successfully: {model_name} version {version}")
    except Exception as e:
        print(f"Error registering model: {e}")
        # Model might already be registered, get latest version
        versions = client.get_latest_versions(model_name)
        if versions:
            version = versions[0].version
            print(f"Using existing model version: {version}")
        else:
            raise

    # Transition to Staging
    print(f"\nTransitioning version {version} to 'Staging'...")
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage="Staging"
    )

    print(f"\nModel {model_name} v{version} is now in Staging")
    print("After successful A/B testing, use promote_to_production() to move to Production")

    return {
        'model_name': model_name,
        'version': version,
        'stage': 'Staging',
        'run_id': run_id
    }


def promote_to_production(model_name=None, version=None):
    """
    Promotes model from Staging to Production.

    Args:
        model_name: Name of the registered model
        version: Model version to promote (if None, promotes latest Staging version)

    Returns:
        dict: Promotion info
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    if model_name is None:
        model_name = MODEL_NAME

    # If version not provided, get latest Staging version
    if version is None:
        staging_versions = client.get_latest_versions(model_name, stages=["Staging"])
        if not staging_versions:
            raise ValueError(f"No Staging version found for model '{model_name}'")
        version = staging_versions[0].version
        print(f"Promoting latest Staging version: {version}")

    print(f"\nPromoting {model_name} v{version} to Production...")
    print("This will archive existing Production versions")

    # Transition to Production (archives old Production versions)
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage="Production",
        archive_existing_versions=True  # Archive old Production versions
    )

    print(f"\n✓ Model {model_name} v{version} is now in Production")
    print("Previous Production versions have been archived")

    return {
        'model_name': model_name,
        'version': version,
        'stage': 'Production'
    }


def list_model_versions(model_name=None):
    """
    Lists all versions of a registered model.

    Args:
        model_name: Name of the model to list versions for
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    if model_name is None:
        model_name = MODEL_NAME

    print(f"\n{'='*60}")
    print(f"Model Versions for: {model_name}")
    print(f"{'='*60}\n")

    try:
        versions = client.search_model_versions(f"name='{model_name}'")

        if not versions:
            print("No versions found")
            return

        for mv in sorted(versions, key=lambda x: int(x.version), reverse=True):
            print(f"Version: {mv.version}")
            print(f"  Stage: {mv.current_stage}")
            print(f"  Run ID: {mv.run_id}")
            print(f"  Created: {mv.creation_timestamp}")
            print()

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MLflow Model Registry Management")
    parser.add_argument("--action", choices=["register", "promote", "list"],
                       default="register", help="Action to perform")
    parser.add_argument("--run-id", help="MLflow run ID for registration")
    parser.add_argument("--version", help="Model version for promotion")
    parser.add_argument("--model-name", help="Model name (default: from config)")

    args = parser.parse_args()

    if args.action == "register":
        result = register_model(model_name=args.model_name, run_id=args.run_id)
        print(f"\nRegistration complete: {result}")

    elif args.action == "promote":
        result = promote_to_production(model_name=args.model_name, version=args.version)
        print(f"\nPromotion complete: {result}")

    elif args.action == "list":
        list_model_versions(model_name=args.model_name)
