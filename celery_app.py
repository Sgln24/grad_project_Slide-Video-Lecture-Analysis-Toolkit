"""Celery application used by the narrated summary video worker."""
import os

from celery import Celery
from dotenv import load_dotenv


load_dotenv()

celery_app = Celery(
    "lectureseek",
    broker=os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0"),
    backend=os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/1"),
    include=["tasks.summary_video_tasks"],
)
celery_app.conf.update(
    accept_content=["json"],
    task_serializer="json",
    result_serializer="json",
    task_track_started=True,
    result_expires=86_400,
    broker_connection_timeout=5,
    task_publish_retry=False,
)
