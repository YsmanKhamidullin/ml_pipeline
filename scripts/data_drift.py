"""
Data Drift Detection using Population Stability Index (PSI)
"""

import pandas as pd
import numpy as np


def calculate_psi(expected, actual, bins=10):
    """
    Calculates PSI (Population Stability Index) between two distributions.

    PSI Interpretation:
    - PSI < 0.1: No drift
    - PSI 0.1-0.2: Moderate drift
    - PSI > 0.2: Significant drift

    Args:
        expected: Baseline distribution (train data)
        actual: Current distribution (new data)
        bins: Number of bins for distribution bucketing

    Returns:
        float: PSI value
    """
    # Create bins based on expected data
    breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))
    breakpoints = np.unique(breakpoints)  # Remove duplicates

    # Handle edge case: if not enough unique values
    if len(breakpoints) < 2:
        breakpoints = np.array([expected.min(), expected.max()])

    # Calculate distributions
    expected_percents = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    actual_percents = np.histogram(actual, bins=breakpoints)[0] / len(actual)

    # Avoid division by zero - add small epsilon
    expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
    actual_percents = np.where(actual_percents == 0, 0.0001, actual_percents)

    # Calculate PSI
    # PSI = sum((actual_% - expected_%) * ln(actual_% / expected_%))
    psi_values = (actual_percents - expected_percents) * np.log(actual_percents / expected_percents)
    psi = np.sum(psi_values)

    return psi


def check_drift(train_path, current_path, threshold=0.2, columns=None):
    """
    Checks for data drift between train and current datasets.

    Args:
        train_path: Path to training data CSV
        current_path: Path to current data CSV
        threshold: PSI threshold for drift detection (default: 0.2)
        columns: List of columns to check (default: all numeric columns)

    Returns:
        bool: True if drift detected (any column PSI > threshold), False otherwise
    """
    # Load datasets
    train_data = pd.read_csv(train_path)
    current_data = pd.read_csv(current_path)

    # Determine columns to check
    if columns is None:
        # Use all numeric columns except target if exists
        numeric_cols = train_data.select_dtypes(include=[np.number]).columns.tolist()
        # Remove 'target' if it exists
        columns = [col for col in numeric_cols if col.lower() not in ['target', 'survived', 'label']]

    # Calculate PSI for each column
    psi_scores = {}
    drift_detected = False

    print("\n=== Data Drift Check ===")
    print(f"Threshold: {threshold}")
    print(f"Checking columns: {columns}\n")

    for column in columns:
        if column not in train_data.columns or column not in current_data.columns:
            print(f"Warning: Column '{column}' not found in both datasets, skipping")
            continue

        psi = calculate_psi(
            train_data[column].dropna().values,
            current_data[column].dropna().values,
            bins=10
        )
        psi_scores[column] = psi

        # Check if drift detected
        status = "DRIFT DETECTED!" if psi > threshold else "OK"
        print(f"{column:30s} PSI: {psi:.4f}  [{status}]")

        if psi > threshold:
            drift_detected = True

    # Summary
    avg_psi = np.mean(list(psi_scores.values()))
    print(f"\n{'='*50}")
    print(f"Average PSI: {avg_psi:.4f}")
    print(f"Drift Detected: {drift_detected}")
    print(f"{'='*50}\n")

    return drift_detected, psi_scores


if __name__ == "__main__":
    # Test the drift detection
    import os
    import sys

    # Add parent directory to path
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import TRAIN_DATA_PATH, CURRENT_DATA_PATH, PSI_THRESHOLD

    if os.path.exists(TRAIN_DATA_PATH) and os.path.exists(CURRENT_DATA_PATH):
        drift_detected, psi_scores = check_drift(
            TRAIN_DATA_PATH,
            CURRENT_DATA_PATH,
            threshold=PSI_THRESHOLD
        )
    else:
        print(f"Error: Data files not found")
        print(f"Train path: {TRAIN_DATA_PATH}")
        print(f"Current path: {CURRENT_DATA_PATH}")
