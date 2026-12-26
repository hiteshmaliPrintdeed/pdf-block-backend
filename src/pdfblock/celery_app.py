"""Celery app for the heavy PDF work — env-configured, DB-less, relocatable (mirrors graphx's
``graphx_processing/celery_app.py``). Run:

    celery -A pdfblock.celery_app worker -Q ingest,detect,render,export --loglevel INFO
"""

from __future__ import annotations

from celery import Celery

from .config import get_settings

app = Celery("pdfblock", include=["pdfblock.tasks"])
app.conf.update(
    broker_url=get_settings().processing_broker_url,
    broker_connection_retry_on_startup=True,
    task_default_queue="ingest",
    task_create_missing_queues=True,
    task_ignore_result=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    worker_max_tasks_per_child=50,
    task_soft_time_limit=600,
    task_time_limit=660,
)
