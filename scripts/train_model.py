"""
Скрипт обучения модели с использованием PyCaret и MLflow
"""

import os
import sys
import pandas as pd
from sklearn.datasets import load_iris
import mlflow
from pycaret.classification import setup, compare_models, save_model, pull

# Добавляем корневую директорию в путь для импорта config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MLFLOW_TRACKING_URI, MODEL_NAME, DATA_DIR, TRAIN_DATA_PATH


def prepare_data():
    """
    Подготовка данных Iris для обучения
    Сохраняет данные в CSV для последующего использования
    """
    print("Loading Iris dataset...")
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['target'] = iris.target

    # Создаём директорию для данных если её нет
    os.makedirs(DATA_DIR, exist_ok=True)

    # Сохраняем train данные
    df.to_csv(TRAIN_DATA_PATH, index=False)
    print(f"Data saved to {TRAIN_DATA_PATH}")

    return df


def train_and_register_model():
    """
    Обучение модели с помощью PyCaret и регистрация в MLflow Model Registry
    """
    # Настройка MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    # Подготовка данных
    data = prepare_data()

    print("\nSetting up PyCaret...")
    # Setup PyCaret с логированием в MLflow
    clf = setup(
        data=data,
        target='target',
        session_id=123,
        log_experiment=True,  # Логирование эксперимента в MLflow
        experiment_name='iris_classification',
        verbose=False
    )

    print("\nComparing models...")
    # Сравнение моделей и выбор лучшей
    best_model = compare_models(sort='Accuracy')

    # Получение результатов сравнения
    results = pull()
    print("\nModel comparison results:")
    print(results.head())

    # Сохранение модели локально
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models')
    os.makedirs(model_path, exist_ok=True)
    save_model(best_model, os.path.join(model_path, 'best_model'))

    print(f"\nModel saved locally to {model_path}")

    # Регистрация модели в MLflow Model Registry
    print("\nRegistering model in MLflow Model Registry...")

    # Получаем текущий run_id
    run = mlflow.active_run()
    if run is None:
        # Если нет активного run, создаём новый
        with mlflow.start_run() as run:
            # Логируем модель
            mlflow.sklearn.log_model(
                best_model,
                "model",
                registered_model_name=MODEL_NAME
            )
            run_id = run.info.run_id
    else:
        run_id = run.info.run_id

    # Создаём клиента MLflow для работы с Model Registry
    client = mlflow.tracking.MlflowClient()

    # Получаем последнюю версию зарегистрированной модели
    model_version_info = client.search_model_versions(f"name='{MODEL_NAME}'")

    if model_version_info:
        latest_version = max([int(mv.version) for mv in model_version_info])

        # Переводим модель в стадию "Staging"
        client.transition_model_version_stage(
            name=MODEL_NAME,
            version=latest_version,
            stage="Staging"
        )

        print(f"Model {MODEL_NAME} version {latest_version} transitioned to 'Staging'")
    else:
        print("Model registered, but version info not found")

    print("\nTraining completed successfully!")


if __name__ == "__main__":
    train_and_register_model()
