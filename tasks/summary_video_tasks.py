"""Background tasks for narrated AI summary videos."""
from celery_app import celery_app
from services.slide_generator_service import generate_narrated_summary_video


@celery_app.task(bind=True, name="summary_video.generate_ai_slides")
def generate_ai_summary_task(self, video_id, transcript, chapters, language):
    def report(progress, message):
        self.update_state(
            state="PROGRESS",
            meta={"progress": progress, "message": message},
        )

    return generate_narrated_summary_video(
        video_id,
        self.request.id,
        transcript,
        chapters,
        language,
        progress_callback=report,
    )
