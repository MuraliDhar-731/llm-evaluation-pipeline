"""Optional Redis-backed task worker, using the same evaluator as local mode."""
import os
from celery import Celery
from core import evaluate_one

app = Celery(
    "llm_eval",
    broker=os.environ.get("CELERY_BROKER_URL", "redis://127.0.0.1:6379/0"),
    backend=os.environ.get("CELERY_RESULT_BACKEND", "redis://127.0.0.1:6379/1"),
)
app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    result_expires=3600,
    broker_connection_retry_on_startup=True,
    task_time_limit=30,
    worker_prefetch_multiplier=1,
)


@app.task(name="llm_eval.evaluate_case")
def evaluate_task(case: dict, profile: str) -> dict:
    return evaluate_one(case, profile)
