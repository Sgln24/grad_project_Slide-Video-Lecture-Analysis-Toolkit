import asyncio
import json
import logging
import re
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from project_paths import EXPORTS_DIR, SUMMARIES_DIR, TRANSCRIPTS_DIR
from schemas import AISlideDeckRequest, AISlideDeckResponse
from services.ai_slide_deck_service import generate_ai_slide_deck

logger = logging.getLogger(__name__)
router = APIRouter(tags=["ai-slides"])
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _json_response_data(value: Any) -> Any:
    if isinstance(value, JSONResponse):
        return json.loads(value.body)
    return value


def _saved_chapters(video_id: str) -> list[dict[str, Any]]:
    path = SUMMARIES_DIR / f"{video_id}.json"
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    chapters = data.get("chapters", []) if isinstance(data, dict) else []
    return chapters if isinstance(chapters, list) else []


def _saved_transcript(video_id: str) -> list[dict[str, Any]]:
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


@router.post(
    "/lectures/{video_id}/generate-ai-slide-deck",
    response_model=AISlideDeckResponse,
)
async def generate_video_slide_deck(
    video_id: str,
    request: AISlideDeckRequest,
) -> AISlideDeckResponse:
    if not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise HTTPException(status_code=422, detail="Invalid video ID.")
    if request.external_processing_consent is not True:
        raise HTTPException(
            status_code=400,
            detail="Consent is required before video transcript and slide text are sent to the configured AI provider.",
        )

    try:
        import main as app_module

        transcript = request.transcript_segments or _saved_transcript(video_id)
        chapters = request.chapters or _saved_chapters(video_id)
        ocr_data = request.ocr_data
        if not ocr_data:
            ocr_response = await app_module.ocr_processor.get_ocr_text(video_id)
            ocr_result = _json_response_data(ocr_response)
            if isinstance(ocr_result, dict) and ocr_result.get("success"):
                ocr_data = ocr_result.get("ocr_results", [])
    except (OSError, json.JSONDecodeError) as error:
        logger.exception("Could not load AI slide context for video %s.", video_id)
        raise HTTPException(status_code=500, detail="Could not read the saved video analysis.") from error

    app_module.summary_processor._refresh_clients()
    provider_chain = app_module.summary_processor._provider_chain(prefer_groq=True)
    if not provider_chain:
        raise HTTPException(
            status_code=503,
            detail=app_module.summary_processor._no_provider_message(),
        )

    task_id = uuid.uuid4().hex
    output_dir = EXPORTS_DIR / "ai-slide-decks" / video_id / task_id
    try:
        result = await asyncio.to_thread(
            generate_ai_slide_deck,
            video_id,
            transcript,
            chapters,
            ocr_data,
            slide_count=request.slide_count,
            language=request.language,
            include_video_frames=request.include_video_frames,
            output_dir=output_dir,
            provider_chain=provider_chain,
            completion=app_module.summary_processor._complete,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        logger.exception("AI slide deck generation failed for video %s.", video_id)
        raise HTTPException(status_code=502, detail=str(error)) from error
    except OSError as error:
        logger.exception("Could not save AI slide deck for video %s.", video_id)
        raise HTTPException(status_code=500, detail="Could not save the generated slide deck.") from error

    base_url = f"/static/exports/ai-slide-decks/{video_id}/{task_id}"
    notice = (
        "No detected slide images were available; the deck contains text-only slides."
        if request.include_video_frames and result["frame_count"] == 0
        else None
    )
    return AISlideDeckResponse(
        video_id=video_id,
        title=result["title"],
        slide_count=result["slide_count"],
        provider=result["provider"],
        model=result["model"],
        pdf_url=f"{base_url}/lecture-slides.pdf",
        frame_count=result["frame_count"],
        notice=notice,
    )
