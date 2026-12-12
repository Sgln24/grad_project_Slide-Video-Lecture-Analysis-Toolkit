import os
import glob
from fastapi.responses import StreamingResponse, JSONResponse
from pathlib import Path
import re
import json

from project_paths import VIDEO_DIR, TRANSCRIPTS_DIR, SCENES_DIR
from . import transcript_versions

class VideoProcessor:
    def __init__(self):
        self.video_dir = str(VIDEO_DIR)

    def get_video_path(self, video_id: str) -> str:
        """Get the path of a video file by its ID."""
        video_files = [
            Path(path) for path in glob.glob(f"{self.video_dir}/{video_id}.*")
            if Path(path).is_file()
        ]
        if not video_files:
            return None
        video_files.sort(key=lambda path: (
            path.name != f"{video_id}.mp4",
            path.suffix.lower() not in {".mp4", ".mkv", ".mov", ".webm"},
            ".f" in path.name,
            path.name,
        ))
        return str(video_files[0])

    async def handle_existing_video(self, video_hash: str, video_path: str, background_tasks):
        """Handle processing for an existing video."""
        from .transcript_processor import TranscriptProcessor
        
        transcript_processor = TranscriptProcessor()
        
        whisper_transcript_path = str(TRANSCRIPTS_DIR / f"{video_hash}_whisper.json")
        has_whisper_transcript = os.path.exists(whisper_transcript_path)

        # Restore whichever transcript/translation the user was last viewing so a
        # reload (or re-selecting this video) doesn't silently revert the language.
        active_source = transcript_versions.get_active_source(video_hash)
        active_language = None
        transcript_source = "whisper"
        active_transcript_path = whisper_transcript_path
        if active_source.get("kind") == "translation":
            language = active_source.get("language")
            candidate_path = TRANSCRIPTS_DIR / f"{video_hash}_translated_{language}.json"
            if language and candidate_path.exists():
                active_transcript_path = str(candidate_path)
                active_language = language
                transcript_source = "translation"
        elif active_source.get("source") == "uploaded":
            candidate_path = TRANSCRIPTS_DIR / f"{video_hash}_uploaded.json"
            if candidate_path.exists():
                active_transcript_path = str(candidate_path)
                transcript_source = "uploaded"

        scenes_path = str(SCENES_DIR / f"{video_hash}.json")
        has_scenes = False
        if os.path.exists(scenes_path):
            try:
                with open(scenes_path, 'r', encoding='utf-8') as file:
                    has_scenes = bool(json.load(file))
            except (OSError, json.JSONDecodeError):
                has_scenes = False
        
        # Load existing scenes if available
        existing_scenes = []
        if has_scenes:
            try:
                with open(scenes_path, 'r', encoding='utf-8') as f:
                    existing_scenes = json.load(f)
            except Exception as e:
                print(f"Error loading existing scenes: {e}")
        
        progress_file = str(TRANSCRIPTS_DIR / f"{video_hash}_whisper_progress.txt")
        transcript_in_progress = os.path.exists(progress_file)
        
        # Load existing transcript if available (the active translation/upload, if any)
        transcript_to_use = None
        if Path(active_transcript_path).is_file():
            try:
                with open(active_transcript_path, 'r', encoding='utf-8') as f:
                    transcript_to_use = json.load(f)
            except Exception as e:
                print(f"Error loading existing transcript: {e}")
                active_language = None
                transcript_source = "whisper"
        
        # Uploaded files do not have a YouTube ID, so do not make a network
        # transcript request using their content hash.
        has_youtube_transcript = False
        
        # Start missing processing tasks
        if not has_whisper_transcript and not transcript_in_progress:
            await transcript_processor.start_whisper_generation(video_hash, video_path, background_tasks)
            transcript_in_progress = True
        
        return JSONResponse({
            "success": True,
            "video_url": f"/video/{video_hash}",
            "video_id": video_hash,
            "transcript": transcript_to_use,
            "has_youtube_transcript": has_youtube_transcript,
            "has_whisper_transcript": has_whisper_transcript,
            "transcript_in_progress": transcript_in_progress,
            "scenes": existing_scenes,
            "is_duplicate": True,
            "transcript_source": transcript_source,
            "active_language": active_language
        })

    async def process_new_video(self, video_hash: str, video_path: str, background_tasks):
        """Start processing for a new video."""
        from .transcript_processor import TranscriptProcessor
        from .scene_processor import SceneProcessor
        from .embedding_processor import EmbeddingProcessor
        
        transcript_processor = TranscriptProcessor()
        scene_processor = SceneProcessor()
        embedding_processor = EmbeddingProcessor()
        
        # Start Whisper transcript generation in the background
        await transcript_processor.start_whisper_generation(video_hash, video_path, background_tasks)
        
        return JSONResponse({
            "success": True,
            "video_url": f"/video/{video_hash}",
            "video_id": video_hash,
            "transcript": None,
            "has_youtube_transcript": False,
            "has_whisper_transcript": False,
            "transcript_in_progress": True,
            "scenes": [],
            "is_duplicate": False
        })

    async def stream_video(self, video_path: str, range_header: str = None):
        """Stream a video file with range support."""
        video_path = Path(video_path)
        file_size = video_path.stat().st_size

        # Parse range header
        start = 0
        end = file_size - 1
        if range_header:
            try:
                range_match = re.match(r'bytes=(\d+)-(\d*)', range_header)
                if range_match:
                    start = int(range_match.group(1))
                    end_group = range_match.group(2)
                    if end_group:
                        end = min(int(end_group), file_size - 1)
            except ValueError:
                raise ValueError("Invalid range header")

        chunk_size = end - start + 1

        headers = {
            'Content-Range': f'bytes {start}-{end}/{file_size}',
            'Accept-Ranges': 'bytes',
            'Content-Length': str(chunk_size),
            'Content-Type': 'video/mp4',
            'Cache-Control': 'public, max-age=3600',
        }

        def video_stream():
            try:
                with open(video_path, 'rb') as video:
                    video.seek(start)
                    remaining = chunk_size
                    chunk = 1024 * 1024  # Reduce proxy overhead for large videos.

                    while remaining > 0:
                        data = video.read(min(chunk, remaining))
                        if not data:
                            break
                        remaining -= len(data)
                        yield data
            except Exception as e:
                print(f"Error streaming video: {str(e)}")
                raise

        return StreamingResponse(
            video_stream(),
            status_code=206 if range_header else 200,
            headers=headers,
            media_type='video/mp4'
        ) 