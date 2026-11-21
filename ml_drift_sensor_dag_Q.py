import os
import json
import logging
import requests
import boto3
import psycopg2
import pandas as pd
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from airflow.models import Variable
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
import mlflow

# --- Конфигурация ---
SCHEDULE_INTERVAL = '45 13 * * *'  # Ежедневно в 13:45
DEFAULT_ARGS = {
    'owner': 'mlops_team',
    'depends_on_past': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# Переменные окружения (лучше вынести в Airflow Connections/Variables)
MLFLOW_TRACKING_URI = Variable.get("MLFLOW_TRACKING_URI", default_var="http://mlflow_server:5000")
MINIO_ENDPOINT = Variable.get("MINIO_ENDPOINT", default_var="http://minio-enterprise:9000")
MINIO_ACCESS_KEY = Variable.get("MINIO_ACCESS_KEY", default_var="minioadmin")
MINIO_SECRET_KEY = Variable.get("MINIO_SECRET_KEY", default_var="minioadmin")
MINIO_BUCKET = "ml-reports"
TELEGRAM_BOT_TOKEN = Variable.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = Variable.get("TELEGRAM_CHAT_ID")

# Настройка MLflow
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("trip_duration_prediction")

def send_telegram_message(message: str):
    """Отправка сообщения в Telegram."""
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}
    requests.post(url, json=payload)

def detect_drift_and_save_report(**kwargs):
    """Генерация отчета Evidently и сохранение его локально."""
    # 1. Получаем новые данные (например, последние 1000 строк из Postgres)
    # В реальном сценарии здесь можно брать данные из Feast Offline Store
    conn_str = "postgresql://postgres:aeiin3439aoin@db-0.db-service.postgres-namespace.svc.cluster.local:5432/taxi_db"
    query = "SELECT * FROM trip_statistics ORDER BY id DESC LIMIT 1000"
    current_data = pd.read_sql(query, conn_str)
    
    # 2. Получаем референсные данные (например, из Feast или сохраненного эталона)
    # reference_data = feast_service.get_historical_features(...)
    # Для примера возьмем первые 1000 строк той же таблицы как "старые" данные
    ref_query = "SELECT * FROM trip_statistics ORDER BY id ASC LIMIT 1000"
    reference_data = pd.read_sql(ref_query, conn_str)

    # 3. Запуск Evidently
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_data, current_data=current_data)
    
    # 4. Анализ результата
    report_dict = report.as_dict()
    # Ищем долю дрейфующих колонок (зависит от версии Evidently, адаптируйте под вашу)
    drift_share = 0.0
    for metric in report_dict.get("metrics", []):
        if "share" in metric.get("result", {}):
            drift_share = metric["result"]["share"]
            break
            
    drift_detected = drift_share >= 0.095  # Ваш порог
    
    # 5. Сохраняем отчет локально для последующей загрузки в S3
    report_path = "/tmp/drift_report.html"
    report.save_html(report_path)
    
    # Передаем результаты в XCom
    kwargs['ti'].xcom_push(key='drift_detected', value=drift_detected)
    kwargs['ti'].xcom_push(key='drift_share', value=drift_share)
    kwargs['ti'].xcom_push(key='report_path', value=report_path)
    
    return drift_detected

def branch_drift_logic(**kwargs):
    ti = kwargs['ti']
    if ti.xcom_pull(key='drift_detected', task_ids='detect_drift'):
        return 'upload_report_to_s3'
    else:
        return 'send_telegram_no_drift'

def upload_report_to_s3(**kwargs):
    ti = kwargs['ti']
    report_path = ti.xcom_pull(key='report_path', task_ids='detect_drift')
    drift_share = ti.xcom_pull(key='drift_share', task_ids='detect_drift')
    
    # Инициализация S3 клиента (MinIO)
    s3_client = boto3.client(
        's3',
        endpoint_url=MINIO_ENDPOINT,
        aws_access_key_id=MINIO_ACCESS_KEY,
        aws_secret_access_key=MINIO_SECRET_KEY
    )
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    s3_key = f"drift_reports/report_{timestamp}.html"
    
    with open(report_path, "rb") as f:
        s3_client.upload_fileobj(f, MINIO_BUCKET, s3_key)
        
    ti.xcom_push(key='s3_report_url', value=f"{MINIO_ENDPOINT}/{MINIO_BUCKET}/{s3_key}")
    logging.info(f"Отчет загружен в S3: {s3_key}")

def evaluate_new_model(**kwargs):
    """Сравнение метрик новой модели с текущей prod-моделью."""
    ti = kwargs['ti']
    # Эти значения должны быть записаны в XCom скриптом обучения в K8s Pod
    new_model_rmse = float(ti.xcom_pull(key='new_model_rmse', task_ids='train_new_model'))
    new_model_uri = ti.xcom_pull(key='new_model_uri', task_ids='train_new_model')
    
    # Получаем метрики текущей prod модели из MLflow
    prod_model = mlflow.search_runs(
        filter_string="tags.stage = 'prod'",
        order_by=["start_time DESC"],
        max_results=1
    )
    
    if prod_model.empty:
        logging.warning("Prod модель не найдена, считаем новую модель лучшей по умолчанию.")
        is_better = True
    else:
        prod_rmse = float(prod_model.iloc[0]['metrics.rmse'])
        logging.info(f"New RMSE: {new_model_rmse}, Prod RMSE: {prod_rmse}")
        # Для RMSE: чем меньше, тем лучше
        is_better = new_model_rmse < (prod_rmse * 0.95) # Новая модель должна быть минимум на 5% лучше
        
    ti.xcom_push(key='is_better', value=is_better)
    ti.xcom_push(key='new_model_uri', value=new_model_uri)
    return is_better

def branch_evaluation_logic(**kwargs):
    ti = kwargs['ti']
    if ti.xcom_pull(key='is_better', task_ids='evaluate_new_model'):
        return 'trigger_canary_release'
    else:
        return 'send_telegram_model_worse'

def register_shadow_model(**kwargs):
    """Регистрация модели как 'shadow', не трогая 'prod'."""
    ti = kwargs['ti']
    new_model_uri = ti.xcom_pull(key='new_model_uri', task_ids='evaluate_new_model')
    
    # В MLflow мы просто добавляем тег, но НЕ делаем mlflow.register_model с stage='Production'
    # Или создаем новую версию в Registry со статусом 'Shadow'/'Staging'
    logging.info(f"Регистрация модели {new_model_uri} как Shadow/Challenger. Prod остается нетронутым.")
    # Здесь может быть логика MLflow Registry:
    # client.transition_model_version_stage(name="trip_model", version=new_version, stage="Shadow")

def clear_postgres_data(**kwargs):
    """Очистка таблицы синтетических данных для нового цикла."""
    conn_str = "postgresql://postgres:aeiin3439aoin@db-0.db-service.postgres-namespace.svc.cluster.local:5432/taxi_db"
    conn = psycopg2.connect(conn_str)
    try:
        with conn.cursor() as cur:
            logging.warning("ОЧИСТКА ТАБЛИЦЫ trip_statistics. Это необратимо!")
            cur.execute("TRUNCATE TABLE trip_statistics;")
        conn.commit()
        logging.info("Таблица успешно очищена.")
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        conn.close()

# --- Определение DAG ---
with DAG(
    dag_id='synthetic_data_drift_and_retrain',
    default_args=DEFAULT_ARGS,
    schedule_interval=SCHEDULE_INTERVAL,
    start_date=datetime(2026, 11, 1),
    catchup=False,
    tags=['mlops', 'drift', 'retrain'],
) as dag:

    start = EmptyOperator(task_id='start')

    detect_drift = PythonOperator(
        task_id='detect_drift',
        python_callable=detect_drift_and_save_report,
        provide_context=True,
        # Если Evidently требует много памяти, лучше вынести это в KubernetesPodOperator
    )

    branch_drift = BranchPythonOperator(
        task_id='branch_drift',
        python_callable=branch_drift_logic,
        provide_context=True,
    )

    upload_report = PythonOperator(
        task_id='upload_report_to_s3',
        python_callable=upload_report_to_s3,
        provide_context=True,
    )

    # Обучение модели в изолированном K8s Pod
    train_model = KubernetesPodOperator(
        task_id='train_new_model',
        namespace='mlops-ns', # Замените на ваш namespace
        image='169.58.244.233:5050/root/taska1/model-trainer:latest', # Ваш образ для обучения
        cmds=['python', '/app/train.py'],
        env_vars={
            'MLFLOW_TRACKING_URI': MLFLOW_TRACKING_URI,
            'FEAST_REDIS_HOST': 'feast-redis.mlops-ns.svc.cluster.local',
        },
        # Проброс секретов (пример)
        # secrets=[Secret('env', 'DB_PASSWORD', 'trip-generator-db', 'DB_PASSWORD')],
        is_delete_operator_pod=True,
        do_xcom_push=True, # Важно: скрипт train.py должен печатать метрики в stdout или писать в файл, который Airflow прочитает, 
                            # либо использовать Airflow XCom через Custom K8s Operator. 
                            # Упрощенный вариант: скрипт пишет результат в MinIO, а следующий таск его читает.
        # Для полноценного XCom в K8s лучше использовать Airflow 2.x KubernetesPodOperator с mount_xcom
    )

    evaluate = PythonOperator(
        task_id='evaluate_new_model',
        python_callable=evaluate_new_model,
        provide_context=True,
    )

    branch_eval = BranchPythonOperator(
        task_id='branch_evaluation',
        python_callable=branch_evaluation_logic,
        provide_context=True,
    )

    trigger_canary = PythonOperator(
        task_id='trigger_canary_release',
        python_callable=lambda: logging.info("Вызов внешнего API для запуска Canary Deployment (например, Argo Rollouts)"),
        # В реальности здесь будет requests.post к вашему deployment-controller
    )

    register_shadow = PythonOperator(
        task_id='register_shadow_model',
        python_callable=register_shadow_model,
        provide_context=True,
    )

    clear_data = PythonOperator(
        task_id='clear_postgres_data',
        python_callable=clear_postgres_data,
        trigger_rule='all_success', # Выполнять только если все предыдущие шаги успешны
    )

    # Ветки "Нет дрейфа" или "Модель хуже"
    send_no_drift = PythonOperator(
        task_id='send_telegram_no_drift',
        python_callable=lambda: send_telegram_message("✅ Дрифта данных не обнаружено. Обучение не требуется."),
    )

    send_worse = PythonOperator(
        task_id='send_telegram_model_worse',
        python_callable=lambda: send_telegram_message("⚠️ Дрифт обнаружен, но новая модель не превзошла Prod по метрикам. Откат."),
    )

    end = EmptyOperator(task_id='end', trigger_rule='none_failed_min_one_success')

    # --- Оркестрация потоков ---
    start >> detect_drift >> branch_drift
    
    # Ветка Дрифта
    branch_drift >> upload_report >> train_model >> evaluate >> branch_eval
    branch_eval >> trigger_canary >> register_shadow >> clear_data >> end
    
    # Ветки "Нет"
    branch_drift >> send_no_drift >> end
    branch_eval >> send_worse >> end