# ML Pipeline: от мониторинга до A/B теста

Полноценный ML-пайплайн с автоматическим обнаружением data drift, переобучением моделей и A/B тестированием.

## Структура проекта

```
ml_pipeline/
├── dags/
│   ├── drift_monitoring_dag.py    # Airflow DAG для мониторинга drift
│   └── drift_dag.py               # Упрощенная версия DAG
├── scripts/
│   ├── data_drift.py              # Функции расчета PSI и проверки drift
│   ├── train_pycaret.py           # Автоматическое обучение через PyCaret
│   ├── register_model.py          # Регистрация моделей в MLflow
│   ├── analyze_ab_test.py         # Анализ результатов A/B теста
│   └── train_model.py             # Объединенный скрипт обучения (legacy)
├── app/
│   └── flask_app.py               # Flask API с A/B роутингом
├── logs/
│   └── predictions.csv            # Логи предсказаний
├── data/
│   ├── train.csv                  # Обучающие данные
│   └── current.csv                # Текущие данные для проверки drift
├── models/                        # Сохраненные модели
├── config.py                      # Конфигурация
├── requirements.txt               # Зависимости
├── app.py                         # Flask API (legacy)
└── README.md
```

## Компоненты пайплайна

### 1. Data Drift Detection (PSI)
**Файл**: `scripts/data_drift.py`

- Расчет Population Stability Index (PSI) для обнаружения drift
- PSI < 0.1: нет drift
- PSI 0.1-0.2: умеренный drift
- PSI > 0.2: значительный drift (требуется переобучение)

### 2. AutoML с PyCaret
**Файл**: `scripts/train_pycaret.py`

- Автоматическое сравнение моделей (Logistic Regression, Random Forest, XGBoost, LightGBM и др.)
- Логирование всех экспериментов в MLflow
- Выбор лучшей модели по Accuracy

### 3. MLflow Model Registry
**Файл**: `scripts/register_model.py`

- Регистрация моделей в MLflow Registry
- Управление стадиями: Staging → Production
- Архивирование старых версий

### 4. Airflow Orchestration
**Файл**: `dags/drift_monitoring_dag.py`

- Ежедневная проверка data drift
- Автоматическое переобучение при обнаружении drift
- Граф: check → decide → [retraining | skip] → end

### 5. A/B Testing API
**Файл**: `app/flask_app.py`

- Роутинг запросов между Production и Staging моделями
- Динамическая настройка распределения трафика
- Логирование всех предсказаний для анализа

### 6. A/B Test Analysis
**Файл**: `scripts/analyze_ab_test.py`

- Статистический анализ результатов (Chi-square, T-test)
- Сравнение метрик моделей
- Рекомендации по продвижению модели в Production

---

## Установка

### 1. Создание виртуального окружения

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# или
.venv\Scripts\activate     # Windows
```

### 2. Установка зависимостей

```bash
cd ml_pipeline
pip install -r requirements.txt
```

**Note**: Apache Airflow закомментирован в `requirements.txt`. Установите его отдельно если нужен:

```bash
pip install apache-airflow==2.7.3
```

---

## Использование

### Шаг 1: Запуск MLflow Tracking Server

MLflow используется для отслеживания экспериментов и управления моделями.

```bash
mlflow server --host 127.0.0.1 --port 5000
```

MLflow UI доступен по адресу: **http://127.0.0.1:5000**

### Шаг 2: Обучение модели

#### Вариант A: Используя отдельные скрипты (рекомендуется)

```bash
# 1. Обучение модели
python scripts/train_pycaret.py

# 2. Регистрация в MLflow Registry (Staging)
python scripts/register_model.py

# 3. Просмотр версий моделей
python scripts/register_model.py --action list

# 4. Продвижение в Production (после успешного A/B теста)
python scripts/register_model.py --action promote --version 1
```

#### Вариант B: Используя объединенный скрипт

```bash
python scripts/train_model.py
```

### Шаг 3: Подготовка данных для drift detection

Скрипт обучения автоматически создает `data/train.csv`. Для тестирования drift нужно создать `data/current.csv`:

```bash
# Копируем train.csv как current.csv для теста
cp data/train.csv data/current.csv

# Или создаем с модификациями для симуляции drift
python scripts/data_drift.py
```

### Шаг 4: Проверка Data Drift

```bash
python scripts/data_drift.py
```

Вывод:
```
=== Data Drift Check ===
Threshold: 0.2
Checking columns: ['sepal length (cm)', 'sepal width (cm)', ...]

sepal length (cm)              PSI: 0.0234  [OK]
sepal width (cm)               PSI: 0.0189  [OK]
...

Average PSI: 0.0211
Drift Detected: False
```

### Шаг 5: Запуск Flask API с A/B Testing

```bash
python app/flask_app.py
```

API доступен по адресу: **http://localhost:5001**

#### Эндпоинты:

**Health Check:**
```bash
curl http://localhost:5001/health
```

**Prediction (с A/B роутингом):**
```bash
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": [5.1, 3.5, 1.4, 0.2],
    "user_id": 123
  }'
```

**Изменение распределения трафика:**
```bash
# Установить 80% на Production, 20% на Staging
curl -X POST http://localhost:5001/set_traffic \
  -H "Content-Type: application/json" \
  -d '{"split": 0.8}'
```

**Статистика предсказаний:**
```bash
curl http://localhost:5001/stats
```

### Шаг 6: Анализ результатов A/B теста

После накопления достаточного количества предсказаний:

```bash
python scripts/analyze_ab_test.py
```

Вывод:
```
==============================================================
PREDICTION DISTRIBUTION
==============================================================

Production model predictions:
  Distribution: {0: 45, 1: 32, 2: 23}
  Mean: 0.780
  Std: 0.814

Staging model predictions:
  Distribution: {0: 38, 1: 28, 2: 19}
  Mean: 0.775
  Std: 0.810

==============================================================
STATISTICAL SIGNIFICANCE TEST
==============================================================

Chi-square test:
  Chi2 statistic: 2.3456
  P-value: 0.3091

  → No statistically significant difference (p >= 0.05)

==============================================================
RECOMMENDATION
==============================================================

KEEP CURRENT PRODUCTION MODEL

  ✓ Statistically significant difference detected
  → Current Production model performs similarly to Staging
```

### Шаг 7: Настройка Airflow (Опционально)

#### Инициализация Airflow

```bash
# Установить AIRFLOW_HOME
export AIRFLOW_HOME=$(pwd)/airflow_home  # Linux/Mac
# или
set AIRFLOW_HOME=%cd%\airflow_home       # Windows

# Инициализация БД
airflow db init

# Создание пользователя admin
airflow users create \
    --username admin \
    --firstname Admin \
    --lastname User \
    --role Admin \
    --email admin@example.com \
    --password admin
```

#### Копирование DAG

```bash
cp dags/drift_monitoring_dag.py $AIRFLOW_HOME/dags/
```

#### Запуск Airflow

**Терминал 1** - Scheduler:
```bash
airflow scheduler
```

**Терминал 2** - Webserver:
```bash
airflow webserver --port 8080
```

Airflow UI: **http://localhost:8080** (admin/admin)

#### Ручной запуск DAG

```bash
airflow dags trigger drift_monitoring_and_retraining
```

---

## Workflow полного цикла

### 1. Первоначальная настройка

```bash
# Запустить MLflow
mlflow server --host 127.0.0.1 --port 5000

# Обучить первую модель
python scripts/train_pycaret.py

# Зарегистрировать в Staging
python scripts/register_model.py

# Продвинуть в Production
python scripts/register_model.py --action promote
```

### 2. Запуск A/B теста

```bash
# Обучить новую модель (будет в Staging)
python scripts/train_pycaret.py
python scripts/register_model.py

# Запустить Flask API
python app/flask_app.py

# Отправить тестовые запросы
for i in {1..100}; do
  curl -X POST http://localhost:5001/predict \
    -H "Content-Type: application/json" \
    -d "{\"features\": [5.1, 3.5, 1.4, 0.2], \"user_id\": $i}" \
    -s > /dev/null
done
```

### 3. Анализ и продвижение

```bash
# Анализировать результаты
python scripts/analyze_ab_test.py

# Если Staging лучше - продвинуть в Production
python scripts/register_model.py --action promote --version 2
```

### 4. Мониторинг drift

```bash
# Проверка drift вручную
python scripts/data_drift.py

# Или через Airflow (автоматически ежедневно)
airflow dags trigger drift_monitoring_and_retraining
```

---

## Конфигурация

Все настройки в **`config.py`**:

```python
# Data Drift
PSI_THRESHOLD = 0.2  # Порог для определения drift

# MLflow
MLFLOW_TRACKING_URI = 'http://localhost:5000'
MODEL_NAME = 'iris_classifier'

# A/B Testing
TRAFFIC_SPLIT = 0.7  # 70% Production, 30% Staging
```

---

## Troubleshooting

### Проблема: "Model not found"

**Решение:**
- Убедитесь, что MLflow server запущен
- Проверьте, что модель обучена: `python scripts/train_pycaret.py`
- Зарегистрируйте модель: `python scripts/register_model.py`
- Переведите в нужную стадию: `python scripts/register_model.py --action promote`

### Проблема: "Connection refused" при подключении к MLflow

**Решение:**
- Проверьте, что MLflow server работает: `mlflow server --host 127.0.0.1 --port 5000`
- Проверьте `MLFLOW_TRACKING_URI` в `config.py`

### Проблема: DAG не появляется в Airflow UI

**Решение:**
- Проверьте, что файл скопирован в `$AIRFLOW_HOME/dags/`
- Подождите ~30 секунд (Airflow сканирует папку периодически)
- Проверьте логи scheduler: `airflow scheduler`

### Проблема: UnicodeEncodeError на Windows

**Решение:**
- Установите переменную окружения: `set PYTHONIOENCODING=utf-8`
- Или используйте: `chcp 65001` в командной строке

---

## Примеры использования

### Пример 1: Базовый workflow

```bash
# 1. Запуск сервисов
mlflow server --host 127.0.0.1 --port 5000 &
python app/flask_app.py &

# 2. Обучение и регистрация
python scripts/train_pycaret.py
python scripts/register_model.py --action promote

# 3. Тестирование API
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

### Пример 2: A/B тест с динамическим изменением трафика

```bash
# Начать с 50/50
curl -X POST http://localhost:5001/set_traffic -H "Content-Type: application/json" -d '{"split": 0.5}'

# Отправить запросы...

# Постепенно увеличивать долю Staging
curl -X POST http://localhost:5001/set_traffic -H "Content-Type: application/json" -d '{"split": 0.3}'  # 30% Prod
curl -X POST http://localhost:5001/set_traffic -H "Content-Type: application/json" -d '{"split": 0.1}'  # 10% Prod

# Анализировать
python scripts/analyze_ab_test.py
```

### Пример 3: Мониторинг drift

```bash
# Создать данные с drift (добавить шум)
python -c "
import pandas as pd
import numpy as np
df = pd.read_csv('data/train.csv')
df_drift = df + np.random.normal(0, 0.5, df.shape)
df_drift['target'] = df['target']
df_drift.to_csv('data/current.csv', index=False)
"

# Проверить drift
python scripts/data_drift.py
# Ожидаемый результат: Drift Detected: True

# Запустить переобучение через Airflow
airflow dags trigger drift_monitoring_and_retraining
```

---

## Полезные ссылки

- **MLflow Documentation**: https://mlflow.org/docs/latest/index.html
- **PyCaret Documentation**: https://pycaret.gitbook.io/docs
- **Apache Airflow Documentation**: https://airflow.apache.org/docs/

---

## Лицензия

Учебный проект для демонстрации ML-пайплайна.
