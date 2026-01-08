"""
Configuration for ML Pipeline
"""

import os

# ============================================================================
# Data Drift Configuration
# ============================================================================
PSI_THRESHOLD = 0.2  # PSI > 0.2 indicates significant drift
DRIFT_CHECK_COLUMNS = None  # None = check all numeric columns

# ============================================================================
# MLflow Configuration
# ============================================================================
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')
EXPERIMENT_NAME = 'iris_classification'
MODEL_NAME = 'iris_classifier'

# ============================================================================
# PyCaret Configuration
# ============================================================================
TARGET_COLUMN = 'target'  # For Iris dataset
SESSION_ID = 42  # Random seed for reproducibility

# ============================================================================
# Flask A/B Testing Configuration
# ============================================================================
TRAFFIC_SPLIT = 0.7  # 70% to Production, 30% to Staging
LOG_PATH = os.path.join(os.path.dirname(__file__), 'logs', 'predictions.csv')

# ============================================================================
# Data Paths
# ============================================================================
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
TRAIN_DATA_PATH = os.path.join(DATA_DIR, 'train.csv')
CURRENT_DATA_PATH = os.path.join(DATA_DIR, 'current.csv')

# ============================================================================
# Model Paths
# ============================================================================
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')

# ============================================================================
# PSI Configuration
# ============================================================================
PSI_BINS = 10  # Number of bins for PSI calculation

# ============================================================================
# Airflow Configuration
# ============================================================================
AIRFLOW_HOME = os.getenv('AIRFLOW_HOME', os.path.join(os.path.dirname(__file__), '..', 'airflow_home'))
