"""
Flask API for Model Predictions with A/B Testing
"""

import os
import sys
import csv
import random
from datetime import datetime
import pandas as pd
from flask import Flask, request, jsonify, render_template
import mlflow
from mlflow.tracking import MlflowClient

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MLFLOW_TRACKING_URI, MODEL_NAME, LOG_PATH

app = Flask(__name__)

# Global configuration
TRAFFIC_SPLIT = 0.7  # 70% Production, 30% Staging

# Model cache
models = {
    'Production': None,
    'Staging': None
}


def load_models():
    """
    Loads Production and Staging models from MLflow Model Registry.

    Returns:
        tuple: (production_model, staging_model)
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    print("Loading models from MLflow Model Registry...")

    try:
        # Load Production model
        production_uri = f"models:/{MODEL_NAME}/Production"
        models['Production'] = mlflow.pyfunc.load_model(production_uri)
        print(f"[OK] Loaded Production model")
    except Exception as e:
        print(f"[WARNING] Production model not available: {e}")
        models['Production'] = None

    try:
        # Load Staging model
        staging_uri = f"models:/{MODEL_NAME}/Staging"
        models['Staging'] = mlflow.pyfunc.load_model(staging_uri)
        print(f"[OK] Loaded Staging model")
    except Exception as e:
        print(f"[WARNING] Staging model not available: {e}")
        models['Staging'] = None

    return models['Production'], models['Staging']


def log_prediction(timestamp, model_version, features, prediction):
    """
    Logs prediction to CSV file for later analysis.

    Args:
        timestamp: Prediction timestamp
        model_version: 'Production' or 'Staging'
        features: Input features (dict or list)
        prediction: Model prediction
    """
    # Ensure logs directory exists
    log_dir = os.path.dirname(LOG_PATH)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    # Check if file exists
    file_exists = os.path.isfile(LOG_PATH)

    # Write to CSV
    with open(LOG_PATH, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        # Write header if new file
        if not file_exists:
            writer.writerow(['timestamp', 'model_version', 'input', 'prediction'])

        # Write prediction
        # Convert features to string for storage
        features_str = str(features) if isinstance(features, dict) else str(list(features))
        writer.writerow([timestamp, model_version, features_str, prediction])


@app.route('/', methods=['GET'])
def index():
    """Main page with web interface."""
    return render_template('index.html')


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    production_loaded = models['Production'] is not None
    staging_loaded = models['Staging'] is not None

    return jsonify({
        'status': 'healthy',
        'models': {
            'production': 'loaded' if production_loaded else 'not loaded',
            'staging': 'loaded' if staging_loaded else 'not loaded'
        },
        'traffic_split': TRAFFIC_SPLIT
    }), 200


@app.route('/predict', methods=['POST'])
def predict():
    """
    Prediction endpoint with A/B routing.

    Request JSON:
    {
        "features": [5.1, 3.5, 1.4, 0.2],  // or dict with feature names
        "user_id": 123  // optional, for consistent routing
    }

    Response:
    {
        "prediction": 0,
        "model_version": "Production",
        "timestamp": "2024-01-08T12:00:00"
    }
    """
    try:
        data = request.json

        if not data:
            return jsonify({'error': 'No data provided'}), 400

        # Extract features
        features = data.get('features')
        user_id = data.get('user_id')

        if features is None:
            return jsonify({'error': 'Missing features'}), 400

        # A/B Routing Decision
        # Option 1: User ID based routing (consistent per user)
        if user_id is not None:
            use_production = (user_id % 2 == 0)
        # Option 2: Random routing based on traffic split
        else:
            use_production = (random.random() < TRAFFIC_SPLIT)

        model_version = 'Production' if use_production else 'Staging'

        # Get model
        model = models[model_version]

        if model is None:
            # Fallback to other model if selected one is not available
            fallback_version = 'Staging' if use_production else 'Production'
            model = models[fallback_version]

            if model is None:
                return jsonify({'error': 'No models available'}), 500

            model_version = fallback_version

        # Prepare input for prediction
        # Expected features for Iris: [sepal length, sepal width, petal length, petal width]
        if isinstance(features, dict):
            # If features are provided as dict, create DataFrame
            input_df = pd.DataFrame([features])
        elif isinstance(features, list):
            # If features are list, create DataFrame with expected column names
            feature_names = [
                'sepal length (cm)',
                'sepal width (cm)',
                'petal length (cm)',
                'petal width (cm)'
            ]
            if len(features) != len(feature_names):
                return jsonify({
                    'error': f'Expected {len(feature_names)} features, got {len(features)}'
                }), 400
            input_df = pd.DataFrame([features], columns=feature_names)
        else:
            return jsonify({'error': 'Features must be list or dict'}), 400

        # Make prediction
        prediction = model.predict(input_df)

        # Extract prediction value
        prediction_value = int(prediction[0]) if hasattr(prediction[0], '__int__') else prediction[0]

        # Log prediction
        timestamp = datetime.now().isoformat()
        log_prediction(timestamp, model_version, features, prediction_value)

        # Return response
        return jsonify({
            'prediction': prediction_value,
            'model_version': model_version,
            'timestamp': timestamp
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/set_traffic', methods=['POST'])
def set_traffic():
    """
    Dynamically adjust traffic split between Production and Staging.

    Request JSON:
    {
        "split": 0.8  // 80% to Production, 20% to Staging
    }

    Response:
    {
        "traffic_split": 0.8,
        "message": "Traffic split updated"
    }
    """
    global TRAFFIC_SPLIT

    try:
        data = request.json

        if not data or 'split' not in data:
            return jsonify({'error': 'Missing split parameter'}), 400

        new_split = float(data['split'])

        # Validate split value
        if not 0 <= new_split <= 1:
            return jsonify({'error': 'Split must be between 0 and 1'}), 400

        TRAFFIC_SPLIT = new_split

        print(f"Traffic split updated: {TRAFFIC_SPLIT*100:.0f}% Production, {(1-TRAFFIC_SPLIT)*100:.0f}% Staging")

        return jsonify({
            'traffic_split': TRAFFIC_SPLIT,
            'message': 'Traffic split updated successfully'
        }), 200

    except ValueError:
        return jsonify({'error': 'Invalid split value'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/stats', methods=['GET'])
def stats():
    """
    Get statistics about predictions.

    Returns prediction counts and ratios for each model version.
    """
    try:
        if not os.path.isfile(LOG_PATH):
            return jsonify({
                'message': 'No prediction logs yet',
                'total_predictions': 0
            }), 200

        # Read logs
        df = pd.read_csv(LOG_PATH)

        # Calculate statistics
        total = len(df)
        production_count = len(df[df['model_version'] == 'Production'])
        staging_count = len(df[df['model_version'] == 'Staging'])

        return jsonify({
            'total_predictions': total,
            'production_predictions': production_count,
            'staging_predictions': staging_count,
            'production_ratio': production_count / total if total > 0 else 0,
            'staging_ratio': staging_count / total if total > 0 else 0,
            'current_traffic_split': TRAFFIC_SPLIT
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("="*60)
    print("Flask API for Model Predictions with A/B Testing")
    print("="*60)
    print(f"\nMLflow Tracking URI: {MLFLOW_TRACKING_URI}")
    print(f"Model Name: {MODEL_NAME}")
    print(f"Predictions Log: {LOG_PATH}")
    print(f"\nInitial Traffic Split: {TRAFFIC_SPLIT*100:.0f}% Production / {(1-TRAFFIC_SPLIT)*100:.0f}% Staging")

    # Load models on startup
    load_models()

    print("\n" + "="*60)
    print("Starting Flask server on http://0.0.0.0:5001")
    print("="*60)
    print("\nEndpoints:")
    print("  GET  /health       - Health check")
    print("  POST /predict      - Make prediction with A/B routing")
    print("  POST /set_traffic  - Adjust traffic split")
    print("  GET  /stats        - Get prediction statistics")
    print("\n" + "="*60 + "\n")

    app.run(host='0.0.0.0', port=5001, debug=True)
