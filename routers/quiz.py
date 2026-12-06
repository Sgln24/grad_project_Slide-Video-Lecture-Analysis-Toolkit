import json
import logging
import os
import re
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from project_paths import EXPORTS_DIR, SUMMARIES_DIR, TRANSCRIPTS_DIR
from schemas import QuizRequest, QuizResponse
from services.quiz_service import generate_lecture_quiz

logger = logging.getLogger(__name__)
router = APIRouter(tags=["quiz"])
QUIZ_DIR = EXPORTS_DIR / "quizzes"
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _read_json_response(value: Any) -> Any:
    if isinstance(value, JSONResponse):
        return json.loads(value.body)
    return value


def _read_saved_transcript(video_id: str) -> list[dict[str, Any]]:
    for suffix in ("uploaded", "whisper", "youtube", ""):
        filename = f"{video_id}_{suffix}.json" if suffix else f"{video_id}.json"
        path = TRANSCRIPTS_DIR / filename
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        segments = data.get("segments", []) if isinstance(data, dict) else data
        if isinstance(segments, list):
            return segments
    return []


def _read_saved_chapters(video_id: str) -> list[dict[str, Any]]:
    path = SUMMARIES_DIR / f"{video_id}.json"
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    chapters = data.get("chapters", []) if isinstance(data, dict) else []
    return chapters if isinstance(chapters, list) else []


def _save_quiz(quiz: QuizResponse) -> None:
    QUIZ_DIR.mkdir(parents=True, exist_ok=True)
    target = QUIZ_DIR / f"{quiz.video_id}.json"
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        quiz.model_dump_json(indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, target)


@router.post("/quiz/generate", response_model=QuizResponse)
async def generate_quiz(request: QuizRequest) -> QuizResponse:
    if not VIDEO_ID_PATTERN.fullmatch(request.video_id):
        raise HTTPException(status_code=422, detail="Invalid video_id.")

    try:
        import main as app_module

        transcript = request.transcript_segments
        if transcript is None:
            transcript = _read_saved_transcript(request.video_id)
        chapters = request.chapters or _read_saved_chapters(request.video_id)

        ocr_response = await app_module.ocr_processor.get_ocr_text(request.video_id)
        ocr_result = _read_json_response(ocr_response)
        ocr_data = (
            ocr_result.get("ocr_results", [])
            if isinstance(ocr_result, dict) and ocr_result.get("success")
            else []
        )
    except (OSError, json.JSONDecodeError) as error:
        logger.exception("Could not load quiz context for video %s.", request.video_id)
        raise HTTPException(status_code=500, detail="Could not read the saved lecture context.") from error

    app_module.summary_processor._refresh_clients()
    provider_chain = app_module.summary_processor._provider_chain(prefer_groq=True)
    if not provider_chain:
        raise HTTPException(
            status_code=503,
            detail=app_module.summary_processor._no_provider_message(),
        )
    try:
        quiz = generate_lecture_quiz(
            request,
            transcript,
            ocr_data,
            chapters,
            provider_chain=provider_chain,
            completion=app_module.summary_processor._complete,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        logger.exception("Quiz generation failed for video %s.", request.video_id)
        raise HTTPException(status_code=502, detail=str(error)) from error

    try:
        _save_quiz(quiz)
    except OSError as error:
        logger.exception("Could not save generated quiz for video %s.", request.video_id)
        raise HTTPException(status_code=500, detail="Could not save the generated quiz.") from error
    return quiz


@router.get("/quiz/{video_id}", response_model=QuizResponse)
async def get_quiz(video_id: str) -> QuizResponse:
    if not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise HTTPException(status_code=422, detail="Invalid video_id.")
    path = QUIZ_DIR / f"{video_id}.json"
    try:
        with path.open("r", encoding="utf-8") as file:
            return QuizResponse.model_validate(json.load(file))
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="No saved quiz exists for this video.") from error
    except (OSError, json.JSONDecodeError, ValueError) as error:
        logger.exception("Saved quiz for video %s is unreadable.", video_id)
        raise HTTPException(status_code=500, detail="The saved quiz could not be read.") from error
