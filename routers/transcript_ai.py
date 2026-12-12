"""AI-assisted transcript review and glossary suggestions."""
import asyncio
import json
import re
import sqlite3
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

import content_edits
from processors import transcript_versions
from project_paths import SCENES_DIR
from services.transcript_ai import (
    TranscriptAIError,
    propose_low_confidence_fixes,
    suggest_transcription_glossary,
)


router = APIRouter()
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _resolve_video_id(lecture_id):
    if not isinstance(lecture_id, str) or not _SAFE_ID.fullmatch(lecture_id):
        raise HTTPException(400, "Invalid lecture ID.")
    try:
        import instructor_lms

        if instructor_lms.DB_PATH.is_file():
            with instructor_lms._connect() as db:
                row = db.execute(
                    "SELECT video_id FROM lectures WHERE id=? OR video_id=? "
                    "ORDER BY CASE WHEN id=? THEN 0 ELSE 1 END LIMIT 1",
                    (lecture_id, lecture_id, lecture_id),
                ).fetchone()
            if row and row["video_id"]:
                video_id = row["video_id"]
                if not _SAFE_ID.fullmatch(video_id):
                    raise HTTPException(400, "The lecture has an invalid video reference.")
                return video_id
    except sqlite3.OperationalError as error:
        if "no such table: lectures" not in str(error).lower():
            raise HTTPException(500, "Could not resolve the lecture's video.") from error
    return lecture_id


def _transcript_snapshot(video_id, data):
    source = data.get("source", "whisper")
    language = data.get("language", "")
    transcript_language = data.get("transcript_language", language)
    version_id = data.get("version_id", "")
    if not all(isinstance(value, str) for value in (source, language, transcript_language, version_id)):
        raise HTTPException(400, "Transcript source, language and version must be text.")
    with content_edits._lock:
        transcript, _context = content_edits._snapshot(
            video_id, "transcript", language, source, version_id, transcript_language,
        )
    return transcript


def _read_scenes(video_id):
    path = SCENES_DIR / f"{video_id}.json"
    if not path.is_file():
        return []
    try:
        scenes = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(500, "Could not read the saved slide transitions.") from error
    if not isinstance(scenes, list):
        raise HTTPException(500, "The saved slide transitions have an invalid format.")
    return scenes


@router.post("/transcription_glossary/{video_id}/suggest")
async def suggest_transcription_glossary_terms(video_id: str, request: Request):
    try:
        data = await request.json()
    except ValueError as error:
        raise HTTPException(400, "Glossary options must be valid JSON.") from error
    if not isinstance(data, dict) or type(data.get("refresh", False)) is not bool:
        raise HTTPException(400, "Glossary options must be an object with a boolean refresh field.")
    resolved_video_id = _resolve_video_id(video_id)
    processor = request.app.state.transcript_processor
    try:
        saved = await asyncio.to_thread(
            processor.read_transcription_glossary_entry, resolved_video_id,
        )
        if saved["saved"] and not data.get("refresh", False):
            return {
                "success": True,
                **saved,
                "message": "Saved glossary terms loaded.",
            }
        result = await suggest_transcription_glossary(
            request.app.state.summary_processor,
            _read_scenes(resolved_video_id),
        )
        if result["terms"]:
            await asyncio.to_thread(
                processor.save_transcription_glossary,
                resolved_video_id,
                result["terms"],
                None,
                result["source"],
            )
        return {"success": True, **result}
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except RuntimeError as error:
        raise HTTPException(500, "Could not load or save glossary terms.") from error


@router.post("/api/lectures/{lecture_id}/transcript/auto-fix")
async def auto_fix_transcript(lecture_id: str, request: Request):
    try:
        data = await request.json()
    except ValueError as error:
        raise HTTPException(400, "Auto-fix options must be valid JSON.") from error
    if not isinstance(data, dict):
        raise HTTPException(400, "Auto-fix options must be an object.")
    video_id = _resolve_video_id(lecture_id)
    transcript = _transcript_snapshot(video_id, data)
    threshold = data.get("threshold", 0.75)
    try:
        suggestions = await propose_low_confidence_fixes(
            request.app.state.summary_processor,
            transcript,
            _read_scenes(video_id),
            threshold,
        )
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except TranscriptAIError as error:
        status = 429 if "rate-limit" in str(error).lower() or "quota" in str(error).lower() else 503
        raise HTTPException(status, str(error)) from error
    return {"success": True, "threshold": float(threshold), "suggestions": suggestions}


@router.post("/api/lectures/{lecture_id}/transcript/normalize-code-switching")
async def normalize_code_switching_transcript(lecture_id: str, request: Request):
    try:
        data = await request.json()
    except ValueError as error:
        raise HTTPException(400, "Normalization options must be valid JSON.") from error
    if not isinstance(data, dict):
        raise HTTPException(400, "Normalization options must be an object.")
    video_id = _resolve_video_id(lecture_id)
    transcript = _transcript_snapshot(video_id, data)
    language = data.get("language") or data.get("transcript_language") or None
    source = "translation" if language else data.get("source", "whisper")
    processor = request.app.state.transcript_processor
    try:
        return await processor.normalize_code_switching(
            video_id,
            transcript,
            request.app.state.summary_processor,
            source=source,
            language=language,
        )
    except (ValueError, RuntimeError) as error:
        raise HTTPException(500, f"Could not normalize the transcript: {error}") from error
