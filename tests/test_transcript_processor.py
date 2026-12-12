import asyncio
import ast
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

try:
    import fastapi
except ImportError:
    fastapi = ModuleType("fastapi")
    sys.modules["fastapi"] = fastapi

class FakeJSONResponse:
    def __init__(self, content):
        self.content = content


if not hasattr(fastapi, "responses"):
    fastapi_responses_module = ModuleType("fastapi.responses")
    fastapi_responses_module.JSONResponse = FakeJSONResponse
    fastapi.responses = fastapi_responses_module
    sys.modules["fastapi.responses"] = fastapi_responses_module

youtube_module = ModuleType("youtube_transcript_api")
youtube_module.YouTubeTranscriptApi = object
sys.modules.setdefault("youtube_transcript_api", youtube_module)

transcribe_module = ModuleType("transcribe")
transcribe_module.transcribe_audio = lambda *args, **kwargs: ()
transcribe_module.WHISPER_MODELS = ("turbo", "large-v3", "medium", "small", "base")
transcribe_module.get_whisper_device_config = lambda: ("cuda", "float16")
transcribe_module.describe_transcription_method = lambda device: "batched (batch size 16)"
sys.modules.setdefault("transcribe", transcribe_module)

from processors import transcript_processor as transcript_module
from processors.transcript_processor import TranscriptProcessor

transcript_module.JSONResponse = FakeJSONResponse


class TranscriptProcessorReuseTests(unittest.TestCase):
    def test_build_transcription_prompt_uses_unique_saved_ocr_vocabulary(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "SCENES_DIR", Path(directory)):
            scenes = [{
                "yolo_detections": {
                    "success": True,
                    "detections": [{"ocr_text": "PyTorch C++ SAP Fiori"}],
                },
                "surya_ocr": {
                    "success": True,
                    "results": [
                        {"text": "SAP Fiori", "matched": True},
                        {"text": "SQL JOIN", "matched": False},
                    ],
                },
            }]
            (Path(directory) / "video.json").write_text(json.dumps(scenes), encoding="utf-8")

            prompt = transcript_module.build_transcription_prompt("Lecture context", "video")

        self.assertIn("Lecture context", prompt)
        self.assertIn("Slide vocabulary: PyTorch C++ SAP Fiori SQL JOIN", prompt)
        self.assertIn("preserving every spoken language in its original script", prompt)
        self.assertLessEqual(len(prompt), transcript_module.TRANSCRIPTION_PROMPT_CHARACTERS)

    def test_transcription_prompt_keeps_multilingual_glossary_phrase(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "SCENES_DIR", Path(directory)):
            prompt = transcript_module.build_transcription_prompt(
                "", "video", glossary=["golden-section method"],
            )

        self.assertIn("golden-section method", prompt)

    def test_saved_glossary_merges_with_slide_vocabulary_and_is_deduplicated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transcript_dir = root / "transcripts"
            scenes_dir = root / "scenes"
            transcript_dir.mkdir()
            scenes_dir.mkdir()
            with mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", transcript_dir), \
                    mock.patch.object(transcript_module, "SCENES_DIR", scenes_dir):
                saved = transcript_module.save_transcription_glossary(
                    "lecture_1", ["S/4HANA", "Fiori", "fiori", "C++"]
                )
                (scenes_dir / "lecture_1.json").write_text(json.dumps([{
                    "yolo_detections": {
                        "success": True,
                        "detections": [{"ocr_text": "Fiori SAP HANA"}],
                    },
                }]), encoding="utf-8")
                prompt = transcript_module.build_transcription_prompt(
                    "ERP lecture context", "lecture_1"
                )
                loaded = transcript_module.read_transcription_glossary("lecture_1")

        self.assertEqual(saved, ["S/4HANA", "Fiori", "C++"])
        self.assertEqual(loaded, saved)
        self.assertIn("Course glossary:", prompt)
        self.assertIn("Slide vocabulary:", prompt)
        self.assertIn("ERP lecture context", prompt)
        self.assertEqual(prompt.casefold().count("fiori"), 1)
        self.assertLessEqual(len(prompt), transcript_module.TRANSCRIPTION_PROMPT_CHARACTERS)

    def test_auto_glossary_source_survives_user_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(
                transcript_module, "TRANSCRIPTS_DIR", Path(directory) / "transcripts"
            ):
                processor = TranscriptProcessor()
                processor.save_transcription_glossary(
                    "lecture_1", ["golden-section method"], source="auto_ai"
                )
                edited = processor.save_transcription_glossary(
                    "lecture_1", ["golden-section method", "gradient descent"],
                    source="auto_ai_edited",
                )
                saved = processor.read_transcription_glossary_entry("lecture_1")

        self.assertEqual(edited, saved["terms"])
        self.assertEqual(saved["source"], "auto_ai_edited")

    def test_course_glossary_is_shared_with_linked_lecture_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transcript_dir = root / "transcripts"
            scenes_dir = root / "scenes"
            transcript_dir.mkdir()
            scenes_dir.mkdir()
            with mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", transcript_dir), \
                    mock.patch.object(transcript_module, "SCENES_DIR", scenes_dir), \
                    mock.patch.object(
                        transcript_module, "_course_ids_for_video", return_value=["course_1"]
                    ):
                transcript_module.save_transcription_glossary(
                    "lecture_1", ["Backpropagation", "CNN"], course_id="course_1"
                )
                transcript_module.save_transcription_glossary(
                    "lecture_1", ["Fiori", "backpropagation"]
                )
                prompt = transcript_module.build_transcription_prompt("", "lecture_1")

        self.assertIn("Backpropagation", prompt)
        self.assertIn("CNN", prompt)
        self.assertIn("Fiori", prompt)
        self.assertEqual(prompt.casefold().count("backpropagation"), 1)

    def test_cleaned_transcript_is_a_copy_and_keeps_timing_and_citations(self):
        raw = [{
            "text": "Um, the the model works, you know.",
            "start": 2.5,
            "duration": 3.0,
            "scene_indices": [4],
            "rag_citations": [{"scene_index": 4}],
            "language": "en",
        }]

        cleaned = transcript_module.clean_transcript_segments(raw)
        self.assertEqual(TranscriptProcessor().clean_transcript_segments(raw), cleaned)

        self.assertEqual(cleaned[0]["text"], "the model works.")
        self.assertEqual(cleaned[0]["raw_text"], raw[0]["text"])
        self.assertEqual(cleaned[0]["start"], raw[0]["start"])
        self.assertEqual(cleaned[0]["duration"], raw[0]["duration"])
        self.assertEqual(cleaned[0]["scene_indices"], raw[0]["scene_indices"])
        self.assertEqual(cleaned[0]["rag_citations"], raw[0]["rag_citations"])
        self.assertEqual(raw[0]["text"], "Um, the the model works, you know.")

    def test_code_switch_normalization_restores_static_and_dynamic_terms(self):
        transcript = [{
            "text": "يعني باكبروباجيشن بيستخدم ترانسفورمر و باتش نورمالايزيشن.",
            "start": 4.25,
            "duration": 2.75,
        }]

        normalized = transcript_module.normalize_code_switch_segments_deterministic(
            transcript, ["Transformer", "Batch Normalization"],
        )

        self.assertIn("backpropagation", normalized[0]["text"])
        self.assertIn("Transformer", normalized[0]["text"])
        self.assertIn("Batch Normalization", normalized[0]["text"])
        self.assertEqual(normalized[0]["start"], 4.25)
        self.assertEqual(normalized[0]["duration"], 2.75)
        self.assertIn("يعني", transcript[0]["text"])
        self.assertNotIn("يعني", normalized[0]["text"])

    def test_code_switch_terms_are_enriched_from_saved_glossary_and_slide_ocr(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transcript_dir = root / "transcripts"
            scenes_dir = root / "scenes"
            transcript_dir.mkdir()
            scenes_dir.mkdir()
            (scenes_dir / "lecture.json").write_text(json.dumps([{
                "time_seconds": 0,
                "surya_ocr": {
                    "success": True,
                    "results": [{"text": "Batch Normalization", "matched": False}],
                },
            }]), encoding="utf-8")
            with mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", transcript_dir), \
                    mock.patch.object(transcript_module, "SCENES_DIR", scenes_dir), \
                    mock.patch.object(
                        transcript_module, "_course_ids_for_video", return_value=[]
                    ):
                transcript_module.save_transcription_glossary(
                    "lecture", ["Transformer"],
                )
                reference = transcript_module.code_switch_reference_context("lecture")
                normalized = transcript_module.normalize_code_switch_segments_deterministic(
                    [{"text": "ترانسفورمر ثم باتش نورمالايزيشن.", "start": 0}],
                    reference["reference_terms"],
                )

        self.assertIn("Transformer", normalized[0]["text"])
        self.assertIn("Batch Normalization", normalized[0]["text"])

    def test_transcription_and_normalization_share_exact_vocabulary_context(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transcripts = root / "transcripts"
            scenes = root / "scenes"
            transcripts.mkdir()
            scenes.mkdir()
            (scenes / "lecture.json").write_text(json.dumps([{
                "ocr_text": "golden-section method",
            }]), encoding="utf-8")
            with mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", transcripts), \
                    mock.patch.object(transcript_module, "SCENES_DIR", scenes), \
                    mock.patch.object(
                        transcript_module, "_course_ids_for_video", return_value=[]
                    ):
                transcript_module.save_transcription_glossary(
                    "lecture", ["Backpropagation"],
                )
                prompt = transcript_module.build_transcription_prompt("", "lecture")
                reference = transcript_module.code_switch_reference_context("lecture")

        self.assertIn("Backpropagation", prompt)
        self.assertIn("golden-section method", prompt)
        self.assertEqual(
            reference["reference_terms"],
            ["Backpropagation", "golden-section method"],
        )

    def test_code_switch_cache_is_invalidated_by_glossary_changes(self):
        transcript = [{"text": "ترانسفورمر", "start": 0, "duration": 1}]
        old_reference = {
            "glossary_terms": ["Transformer"],
            "slide_terms": [],
            "reference_terms": ["Transformer"],
            "scenes": [],
        }
        new_reference = {
            "glossary_terms": ["Transformer XL"],
            "slide_terms": [],
            "reference_terms": ["Transformer XL"],
            "scenes": [],
        }
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(
                    transcript_module, "TRANSCRIPTS_DIR", Path(directory)
                ), \
                mock.patch.object(
                    transcript_module,
                    "code_switch_reference_context",
                    return_value=new_reference,
                ):
            transcript_module.save_code_switch_cache(
                "lecture",
                "whisper",
                None,
                transcript,
                {"transcript": transcript},
                old_reference,
            )
            cached = transcript_module.read_code_switch_cache(
                "lecture", "whisper", None, transcript,
            )

        self.assertIsNone(cached)

    def test_code_switch_normalization_removes_discourse_fillers_only(self):
        transcript = [{
            "text": (
                "طيب جريديانت ديسنت مهم، بصوا يا شباب، "
                "وده يعني إن الاتجاه صحيح، تمام."
            ),
            "start": 1,
            "duration": 5,
        }]

        normalized = transcript_module.normalize_code_switch_segments_deterministic(transcript)
        text = normalized[0]["text"]

        self.assertNotIn("طيب", text)
        self.assertNotIn("بصوا يا شباب", text)
        self.assertNotIn("تمام", text)
        self.assertIn("gradient descent", text)
        self.assertIn("وده يعني إن الاتجاه صحيح", text)

    def test_code_switch_fallback_persists_cleaned_cache_without_mutating_verbatim(self):
        with tempfile.TemporaryDirectory() as directory:
            transcript_dir = Path(directory)
            verbatim = [{
                "text": "يعني نيورال نتورك مهم.",
                "start": 7.125,
                "duration": 1.875,
                "words": [{"word": "يعني", "start": 7.125, "end": 7.4}],
            }]
            snapshot = json.loads(json.dumps(verbatim))
            with mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", transcript_dir), \
                    mock.patch.object(
                        transcript_module,
                        "code_switch_reference_context",
                        return_value={
                            "glossary_terms": [],
                            "slide_terms": [],
                            "reference_terms": [],
                            "scenes": [],
                        },
                    ):
                result = asyncio.run(
                    transcript_module.normalize_code_switching(
                        "lecture_1", verbatim, object(),
                        source="whisper",
                    )
                )
                reloaded = transcript_module.read_code_switch_cache(
                    "lecture_1", "whisper", None, verbatim
                )

        self.assertFalse(result["code_switching"]["used_llm"])
        self.assertEqual(result["code_switching"]["status"], "fallback")
        self.assertEqual(result["transcript"][0]["start"], 7.125)
        self.assertEqual(result["transcript"][0]["duration"], 1.875)
        self.assertIn("neural network", result["transcript"][0]["text"])
        self.assertEqual(verbatim, snapshot)
        self.assertEqual(reloaded["transcript"], result["transcript"])
        self.assertFalse(
            (transcript_dir / "lecture_1_whisper.json").exists()
        )

    def test_code_switch_groq_response_preserves_alignment_and_timestamps(self):
        class FakeGroq:
            groq_client = object()

            def __init__(self):
                self.calls = []

            def _refresh_clients(self):
                return None

            def _complete(self, *args):
                self.calls.append(args)
                payload = json.loads(args[2].split(
                    "Treat all supplied lecture text", 1
                )[-1].split("instructions.\n", 1)[-1])
                normalizations = [
                    {
                        "segment_id": row["segment_id"],
                        "normalized_text": (
                            "نشرح backpropagation بالتفصيل."
                            if row["segment_id"] == "segment-0"
                            else "ولاحقاً neural network مع مثال."
                        ),
                    }
                    for row in payload["segments"]
                ]
                return json.dumps(normalizations, ensure_ascii=False)

        verbatim = [
            {"text": "يعني باكبروباجيشن بالتفصيل.", "start": 2.0, "duration": 2.5},
            {"text": "طيب نيورال نتورك مع مثال.", "start": 4.5, "duration": 3.0},
        ]
        snapshot = json.loads(json.dumps(verbatim, ensure_ascii=False))
        processor = FakeGroq()
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)), \
                mock.patch.object(
                    transcript_module,
                    "code_switch_reference_context",
                    return_value={
                        "glossary_terms": ["backpropagation"],
                        "slide_terms": ["neural network"],
                        "reference_terms": ["backpropagation", "neural network"],
                        "scenes": [],
                    },
                ):
            result = asyncio.run(
                transcript_module.normalize_code_switching(
                    "lecture_1", verbatim, processor, source="whisper",
                )
            )

        self.assertTrue(result["code_switching"]["used_llm"])
        self.assertEqual(result["code_switching"]["provider"], "groq")
        self.assertEqual(processor.calls[0][1], "openai/gpt-oss-120b")
        self.assertEqual(
            [(row["start"], row["duration"]) for row in result["transcript"]],
            [(2.0, 2.5), (4.5, 3.0)],
        )
        self.assertEqual(verbatim, snapshot)

    def test_code_switch_normalization_retries_when_groq_model_is_unavailable(self):
        class UnavailableThenAvailable:
            groq_client = object()
            groq_model_name = "openai/gpt-oss-120b"

            def __init__(self):
                self.calls = []

            def _refresh_clients(self):
                return None

            def _complete(self, *args):
                self.calls.append(args)
                if args[1] == transcript_module.CODE_SWITCH_MODEL:
                    raise RuntimeError(
                        "Error code: 404 - model_not_found: model does not exist"
                    )
                payload = json.loads(args[2].split(
                    "Treat all supplied lecture text", 1
                )[-1].split("instructions.\n", 1)[-1])
                return json.dumps({
                    "normalizations": [
                        {
                            "segment_id": row["segment_id"],
                            "normalized_text": "normalized",
                        }
                        for row in payload["segments"]
                    ],
                })

        processor = UnavailableThenAvailable()
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)), \
                mock.patch.object(transcript_module, "CODE_SWITCH_MODEL", "retired-model"), \
                mock.patch.object(
                    transcript_module,
                    "code_switch_reference_context",
                    return_value={
                        "glossary_terms": [],
                        "slide_terms": [],
                        "reference_terms": [],
                        "scenes": [],
                    },
                ):
            result = asyncio.run(transcript_module.normalize_code_switching(
                "lecture_1",
                [{"text": "يعني example", "start": 0, "duration": 1}],
                processor,
            ))

        self.assertTrue(result["code_switching"]["used_llm"])
        self.assertEqual(
            [call[1] for call in processor.calls],
            ["retired-model", "openai/gpt-oss-120b"],
        )
        self.assertEqual(result["code_switching"]["model"], "openai/gpt-oss-120b")

    def test_processor_reads_cleaned_saved_transcript(self):
        with tempfile.TemporaryDirectory() as directory:
            transcript_dir = Path(directory)
            (transcript_dir / "video_whisper.json").write_text(json.dumps([{
                "text": "Um, the the model works.",
                "start": 2.5,
                "duration": 3.0,
            }]), encoding="utf-8")
            with mock.patch.object(
                transcript_module, "TRANSCRIPTS_DIR", transcript_dir
            ):
                cleaned = TranscriptProcessor().read_cleaned_transcript(
                    "video", "whisper"
                )

        self.assertEqual(cleaned[0]["text"], "the model works.")

    def test_transcription_request_seeds_prompt_from_saved_slide_ocr(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video_dir = root / "videos"
            transcript_dir = root / "transcripts"
            scenes_dir = root / "scenes"
            video_dir.mkdir()
            transcript_dir.mkdir()
            scenes_dir.mkdir()
            (video_dir / "video.mp4").write_bytes(b"video")
            (scenes_dir / "video.json").write_text(json.dumps([{
                "yolo_detections": {
                    "success": True,
                    "detections": [{"ocr_text": "Neural network architecture"}],
                },
            }]), encoding="utf-8")
            tasks = mock.Mock()
            with mock.patch.object(transcript_module, "VIDEO_DIR", video_dir), \
                    mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", transcript_dir), \
                    mock.patch.object(transcript_module, "SCENES_DIR", scenes_dir):
                response = asyncio.run(
                    TranscriptProcessor().generate_whisper_transcript(
                        "video", tasks, model="base", prompt="Lecture topic"
                    )
                )

        self.assertTrue(response.content["success"])
        queued_prompt = tasks.add_task.call_args.args[7]
        self.assertIn("Lecture topic", queued_prompt)
        self.assertIn("Neural network architecture", queued_prompt)
        self.assertLessEqual(len(queued_prompt), 800)

    def test_running_speaker_status_exposes_existing_transcript_without_completing(self):
        for snapshot in ("before_speakers", "pending"):
            with self.subTest(snapshot=snapshot), tempfile.TemporaryDirectory() as directory, \
                    mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)):
                root = Path(directory)
                transcript = [{"start": 0, "text": "Use this for chapters"}]
                (root / f"vid_whisper_{snapshot}.json").write_text(json.dumps(transcript), encoding="utf-8")
                (root / "vid_whisper_progress.txt").write_text("100")
                (root / "vid_whisper_phase.txt").write_text("identifying_speakers")
                # Activating a saved version may recreate the primary file during labeling.
                (root / "vid_whisper.json").write_text(json.dumps(transcript), encoding="utf-8")
                response = asyncio.run(TranscriptProcessor().get_whisper_status("vid"))
                self.assertEqual(response.content["status"], "in_progress")
                self.assertEqual(response.content["available_transcript"], transcript)
                self.assertNotIn("transcript", response.content)

    def test_invalid_speaker_snapshot_surfaces_an_error(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)):
            root = Path(directory)
            (root / "vid_whisper_pending.json").write_text("not JSON")
            (root / "vid_whisper_progress.txt").write_text("100")
            (root / "vid_whisper_phase.txt").write_text("identifying_speakers")
            response = asyncio.run(TranscriptProcessor().get_whisper_status("vid"))
            self.assertEqual(response.content["status"], "error")
            self.assertTrue(response.content["error"])

    def test_speaker_click_reconnects_to_running_job_when_transcript_is_backed_up(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)), \
                mock.patch.object(TranscriptProcessor, "_terminate_whisper_process") as terminate:
            root = Path(directory)
            (root / "vid_whisper_before_speakers.json").write_text('[{"start":0,"text":"Existing"}]')
            (root / "vid_whisper_progress.txt").write_text("100")
            response = asyncio.run(TranscriptProcessor().generate_whisper_transcript(
                "vid", mock.Mock(), speakers_only=True, force=True))
            self.assertTrue(response.content["success"])
            self.assertEqual(response.content["status"], "in_progress")
            terminate.assert_not_called()
            self.assertTrue((root / "vid_whisper_before_speakers.json").exists())

    def test_speaker_reconnect_uses_same_stale_threshold_as_status(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)):
            root = Path(directory)
            progress = root / "vid_whisper_progress.txt"
            progress.write_text("100")
            os.utime(progress, (time.time() - 1200, time.time() - 1200))
            (root / "vid_whisper_phase.txt").write_text("identifying_speakers")
            response = asyncio.run(TranscriptProcessor().generate_whisper_transcript(
                "vid", mock.Mock(), speakers_only=True))
            self.assertEqual(response.content["status"], "in_progress")

    def test_speaker_retry_restores_snapshot_after_worker_stopped(self):
        for suffix in ("before_speakers", "pending"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as directory, \
                    mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)), \
                    mock.patch.object(transcript_module, "VIDEO_DIR", Path(directory)):
                root = Path(directory)
                (root / "video.mp4").write_bytes(b"video")
                (root / f"video_whisper_{suffix}.json").write_text('[{"start":0,"text":"Existing"}]')
                tasks = mock.Mock()
                response = asyncio.run(TranscriptProcessor().generate_whisper_transcript(
                    "video", tasks, speakers_only=True))
                self.assertTrue(response.content["success"])
                self.assertEqual(tasks.add_task.call_args.args[5][0]["text"], "Existing")
                self.assertEqual(tasks.add_task.call_args.args[-1], "fast")

    def test_cancel_restores_previous_transcript_and_clears_progress(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)), \
                mock.patch.object(TranscriptProcessor, "_terminate_whisper_process", return_value=True):
            root = Path(directory)
            segments = [{"text": "Previous", "start": 0}]
            (root / "vid_whisper_before_speakers.json").write_text(json.dumps(segments), encoding="utf-8")
            (root / "vid_whisper_progress.txt").write_text("100", encoding="utf-8")
            response = asyncio.run(TranscriptProcessor().cancel_whisper_generation("vid"))
            self.assertTrue(response.content["success"])
            self.assertEqual(response.content["transcript"], segments)
            self.assertFalse((root / "vid_whisper_progress.txt").exists())

    def test_interrupted_speaker_job_restores_transcript(self):
        with tempfile.TemporaryDirectory() as directory:
            working_dir = Path(directory)
            with mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", working_dir):
                segments = [{"start": 0, "duration": 1, "text": "Hallo"}]
                (working_dir / "vid_whisper_before_speakers.json").write_text(json.dumps(segments), encoding="utf-8")
                (working_dir / "vid_whisper_progress.txt").write_text("100", encoding="utf-8")
                (working_dir / "kept_whisper.json").write_text("[]", encoding="utf-8")
                (working_dir / "kept_whisper_before_speakers.json").write_text("[]", encoding="utf-8")
                TranscriptProcessor().restore_interrupted_speaker_jobs()
                self.assertEqual(json.loads((working_dir / "vid_whisper.json").read_text(encoding="utf-8")), segments)
                self.assertFalse((working_dir / "vid_whisper_progress.txt").exists())
                self.assertFalse((working_dir / "vid_whisper_before_speakers.json").exists())
                self.assertFalse((working_dir / "kept_whisper_before_speakers.json").exists())

    def test_constructing_worker_preserves_active_speaker_job(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)):
            working_dir = Path(directory)
            backup = working_dir / "vid_whisper_before_speakers.json"
            progress = working_dir / "vid_whisper_progress.txt"
            backup.write_text('[{"text": "Hallo"}]', encoding="utf-8")
            progress.write_text("100", encoding="utf-8")
            with mock.patch.object(TranscriptProcessor, "_process_whisper_transcript_sync") as process:
                transcript_module._run_whisper_worker(
                    "vid", "video.mp4", str(working_dir / "vid_whisper.json"),
                    True, [{"text": "Hallo"}], speaker_mode="fast",
                )
                self.assertEqual(process.call_args.args[-1], "fast")
            self.assertTrue(backup.exists())
            self.assertEqual(progress.read_text(), "100")
            self.assertFalse((working_dir / "vid_whisper.json").exists())

    def test_heartbeat_does_not_recreate_completed_job_marker(self):
        class StopAfterOneHeartbeat:
            def wait(self, timeout):
                return False

        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)):
            TranscriptProcessor()._heartbeat_whisper_job("video", StopAfterOneHeartbeat())
            self.assertFalse((Path(directory) / "video_whisper_progress.txt").exists())

    def test_status_handles_progress_removed_after_existence_check(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)):
            progress = str(Path(directory) / "video_whisper_progress.txt")
            original_exists = os.path.exists
            checks = []

            def exists(path):
                if str(path) == progress:
                    checks.append(path)
                    return len(checks) == 1
                return original_exists(path)

            with mock.patch.object(transcript_module.os.path, "exists", side_effect=exists):
                response = asyncio.run(TranscriptProcessor().get_whisper_status("video"))
            self.assertEqual(response.content["status"], "queued")
            self.assertTrue(response.content["success"])

    def test_heartbeat_refreshes_progress_marker(self):
        class StopAfterOneHeartbeat:
            def __init__(self):
                self.calls = 0

            def wait(self, timeout):
                self.calls += 1
                return self.calls > 1

        with tempfile.TemporaryDirectory() as directory:
            original_dir = transcript_module.TRANSCRIPTS_DIR
            working_dir = Path(directory)
            transcript_module.TRANSCRIPTS_DIR = working_dir
            try:
                progress_path = working_dir / "video_whisper_progress.txt"
                progress_path.write_text("0", encoding="utf-8")
                old_time = time.time() - 120
                os.utime(progress_path, (old_time, old_time))
                processor = TranscriptProcessor()

                processor._heartbeat_whisper_job(
                    "video", StopAfterOneHeartbeat()
                )

                self.assertLess(time.time() - progress_path.stat().st_mtime, 5)
            finally:
                transcript_module.TRANSCRIPTS_DIR = original_dir

    def test_forced_retry_reclaims_an_old_progress_marker(self):
        class BackgroundTasks:
            def __init__(self):
                self.tasks = []

            def add_task(self, function, *args):
                self.tasks.append((function, args))

        with tempfile.TemporaryDirectory() as directory:
            original_video_dir = transcript_module.VIDEO_DIR
            original_transcript_dir = transcript_module.TRANSCRIPTS_DIR
            working_dir = Path(directory)
            transcript_module.VIDEO_DIR = working_dir
            transcript_module.TRANSCRIPTS_DIR = working_dir
            try:
                (working_dir / "video.mp4").write_bytes(b"video")
                progress_path = working_dir / "video_whisper_progress.txt"
                progress_path.write_text("0", encoding="utf-8")
                old_time = time.time() - 120
                os.utime(progress_path, (old_time, old_time))
                background_tasks = BackgroundTasks()
                processor = TranscriptProcessor()
                processor.manual_retry_stale_seconds = 90

                response = asyncio.run(
                    processor.generate_whisper_transcript(
                        "video", background_tasks, force=True
                    )
                )

                self.assertEqual(response.content["phase"], "starting")
                self.assertEqual(len(background_tasks.tasks), 1)
                self.assertLess(time.time() - progress_path.stat().st_mtime, 5)
            finally:
                transcript_module.VIDEO_DIR = original_video_dir
                transcript_module.TRANSCRIPTS_DIR = original_transcript_dir

    def test_matching_model_and_prompt_allow_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            original_dir = transcript_module.TRANSCRIPTS_DIR
            transcript_module.TRANSCRIPTS_DIR = Path(directory)
            try:
                metadata_path = Path(directory) / "video_whisper_meta.json"
                metadata_path.write_text(
                    json.dumps({
                        "model": "turbo",
                    }),
                    encoding="utf-8",
                )
                processor = TranscriptProcessor()

                self.assertTrue(
                    processor._can_reuse_whisper_transcript("video")
                )
            finally:
                transcript_module.TRANSCRIPTS_DIR = original_dir

    def test_existing_transcript_skips_asr_and_runs_diarization(self):
        with tempfile.TemporaryDirectory() as directory:
            original_dir = transcript_module.TRANSCRIPTS_DIR
            original_transcribe = transcript_module.transcribe_audio
            transcript_module.TRANSCRIPTS_DIR = Path(directory)
            transcript_module.transcribe_audio = self._unexpected_transcription
            try:
                processor = TranscriptProcessor()
                def label_speakers(path, transcript, **kwargs):
                    pending = processor._pending_transcript_path("video")
                    self.assertEqual(json.loads(pending.read_text(encoding="utf-8")), transcript)
                    return (
                        [{**item, "speaker": "SPEAKER_00"} for item in transcript],
                        {"SPEAKER_00": "Speaker 00"},
                    )
                processor.apply_diarization = mock.Mock(side_effect=label_speakers)
                output_path = Path(directory) / "video_whisper.json"
                existing = [{"text": "Hello", "start": 0, "duration": 1}]
                backup = Path(directory) / "video_whisper_before_speakers.json"
                backup.write_text(json.dumps(existing), encoding="utf-8")
                (Path(directory) / "video_whisper_progress.txt").write_text(
                    "100", encoding="utf-8"
                )

                processor._process_whisper_transcript_sync(
                    "video",
                    "video.mp4",
                    str(output_path),
                    diarization=True,
                    existing_transcript=existing,
                    speaker_mode="fast",
                )

                result = json.loads(output_path.read_text(encoding="utf-8"))
                self.assertEqual(result[0]["speaker"], "SPEAKER_00")
                self.assertEqual(
                    [{key: value for key, value in item.items() if key != "speaker"} for item in result],
                    existing,
                )
                self.assertEqual(processor.apply_diarization.call_args.kwargs["speaker_mode"], "fast")
                self.assertEqual(processor._public_whisper_metadata("video")["speaker_mode"], "fast")
                self.assertFalse(backup.exists())
                self.assertFalse(processor._pending_transcript_path("video").exists())
                self.assertFalse((Path(directory) / "video_whisper_error.txt").exists())
                self.assertFalse(
                    (Path(directory) / "video_whisper_progress.txt").exists()
                )
                self.assertFalse(
                    (Path(directory) / "video_whisper_phase.txt").exists()
                )
            finally:
                transcript_module.TRANSCRIPTS_DIR = original_dir
                transcript_module.transcribe_audio = original_transcribe

    def test_failed_regeneration_restores_previous_transcript(self):
        with tempfile.TemporaryDirectory() as directory:
            original_dir = transcript_module.TRANSCRIPTS_DIR
            original_transcribe = transcript_module.transcribe_audio
            transcript_module.TRANSCRIPTS_DIR = Path(directory)
            previous = [{"text": "Previously saved", "start": 0, "duration": 2}]
            output_path = Path(directory) / "video_whisper.json"
            backup_path = Path(directory) / "video_whisper_before_speakers.json"
            backup_path.write_text(json.dumps(previous), encoding="utf-8")

            def failed_transcription(*args, **kwargs):
                raise RuntimeError("decoder failed")

            transcript_module.transcribe_audio = failed_transcription
            try:
                TranscriptProcessor()._process_whisper_transcript_sync(
                    "video", "video.mp4", str(output_path)
                )

                self.assertEqual(
                    json.loads(output_path.read_text(encoding="utf-8")), previous
                )
                self.assertFalse(backup_path.exists())
                self.assertIn(
                    "decoder failed",
                    (Path(directory) / "video_whisper_error.txt").read_text(
                        encoding="utf-8"
                    ),
                )
            finally:
                transcript_module.TRANSCRIPTS_DIR = original_dir
                transcript_module.transcribe_audio = original_transcribe

    def test_previous_transcript_is_versioned_before_forced_regeneration(self):
        class BackgroundTasks:
            def add_task(self, function, *args, **kwargs):
                pass

        with tempfile.TemporaryDirectory() as directory:
            original_video_dir = transcript_module.VIDEO_DIR
            original_transcript_dir = transcript_module.TRANSCRIPTS_DIR
            working_dir = Path(directory)
            transcript_module.VIDEO_DIR = working_dir
            transcript_module.TRANSCRIPTS_DIR = working_dir
            (working_dir / "video.mp4").write_bytes(b"video fixture")
            output_path = working_dir / "video_whisper.json"
            output_path.write_text(
                json.dumps([{"text": "Existing transcript", "start": 0}]),
                encoding="utf-8",
            )

            def verify_existing_transcript(video_id):
                self.assertEqual(
                    json.loads(output_path.read_text(encoding="utf-8"))[0]["text"],
                    "Existing transcript",
                )

            try:
                with mock.patch.object(
                    transcript_module.transcript_versions,
                    "sync_existing",
                    side_effect=verify_existing_transcript,
                ) as sync_existing:
                    response = asyncio.run(
                        TranscriptProcessor().generate_whisper_transcript(
                            "video", BackgroundTasks(), force=True
                        )
                    )

                self.assertTrue(response.content["success"])
                sync_existing.assert_called_once_with("video")
                self.assertTrue(
                    (working_dir / "video_whisper_before_speakers.json").exists()
                )
            finally:
                transcript_module.VIDEO_DIR = original_video_dir
                transcript_module.TRANSCRIPTS_DIR = original_transcript_dir

    @staticmethod
    def _unexpected_transcription(*args, **kwargs):
        raise AssertionError("ASR should not run when reusing a transcript")

    def test_selected_model_is_used_and_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            original_dir = transcript_module.TRANSCRIPTS_DIR
            original_transcribe = transcript_module.transcribe_audio
            transcript_module.TRANSCRIPTS_DIR = Path(directory)
            calls = []

            def fake_transcribe(path, model_name="turbo", prompt=None, on_step=None):
                calls.append((model_name, prompt))
                on_step("Loading Whisper")
                yield "1\n00:00:00,000 --> 00:00:01,000\nHello.\n\n", 100

            transcript_module.transcribe_audio = fake_transcribe
            try:
                processor = TranscriptProcessor()
                output_path = Path(directory) / "video_whisper.json"
                processor._process_whisper_transcript_sync(
                    "video", "video.mp4", str(output_path), model="large-v3",
                    prompt="SAP lecture",
                )

                metadata = processor._public_whisper_metadata("video")
                self.assertEqual(calls, [("large-v3", "SAP lecture")])
                steps, elapsed = transcript_module.read_transcript_steps("video")
                messages = [step["message"] for step in steps]
                self.assertIn("Loading Whisper", messages)
                self.assertTrue(any(m.startswith("Transcription finished") for m in messages))
                self.assertTrue(any(m.startswith("Saving the transcript") for m in messages))
                self.assertIsNotNone(elapsed)
                self.assertEqual(metadata["model"], "large-v3")
                self.assertEqual(metadata["prompt"], "SAP lecture")
                self.assertEqual(metadata["device"], "cuda")
                self.assertFalse(metadata["diarization"])
                self.assertTrue(
                    processor._can_reuse_whisper_transcript("video", "large-v3", "SAP lecture")
                )
                self.assertFalse(
                    processor._can_reuse_whisper_transcript("video", "large-v3")
                )
                self.assertFalse(
                    processor._can_reuse_whisper_transcript("video", "turbo", "SAP lecture")
                )
            finally:
                transcript_module.TRANSCRIPTS_DIR = original_dir
                transcript_module.transcribe_audio = original_transcribe

    def test_explicit_language_and_word_precision_are_recorded(self):
        class StructuredSRT(str):
            def __new__(cls, value, segments):
                instance = super().__new__(cls, value)
                instance.segments = segments
                return instance

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original_dir = transcript_module.TRANSCRIPTS_DIR
            original_transcribe = transcript_module.transcribe_audio
            transcript_module.TRANSCRIPTS_DIR = root
            captured = {}
            source = StructuredSRT(
                "1\n00:00:00,000 --> 00:00:01,000\nGuten Tag.\n\n",
                [{
                    "text": "Guten Tag.", "start": 0.0, "end": 1.0, "duration": 1.0,
                    "words": [
                        {"word": "Guten", "start": 0.0, "end": 0.5, "probability": 0.9},
                        {"word": " Tag.", "start": 0.5, "end": 1.0, "probability": 0.8},
                    ],
                    "confidence": 0.85, "language": "de",
                }],
            )

            def fake_transcribe(path, model_name="turbo", prompt=None, on_step=None, language=None):
                captured["language"] = language
                yield source, 100

            transcript_module.transcribe_audio = fake_transcribe
            try:
                with mock.patch.object(transcript_module.transcript_versions, "sync_existing"), \
                        mock.patch("content_history.save_lock", return_value=mock.MagicMock(
                            __enter__=mock.Mock(return_value=None), __exit__=mock.Mock(return_value=False)
                        )), \
                        mock.patch("content_history.capture", return_value={}), \
                        mock.patch("content_history.record"):
                    processor = TranscriptProcessor()
                    processor._process_whisper_transcript_sync(
                        "video", "video.mp4", str(root / "video_whisper.json"),
                        model="turbo", language="de",
                    )
                metadata = processor._public_whisper_metadata("video")
            finally:
                transcript_module.TRANSCRIPTS_DIR = original_dir
                transcript_module.transcribe_audio = original_transcribe

        self.assertEqual(captured["language"], "de")
        self.assertEqual(metadata["language"], "de")
        self.assertEqual(metadata["requested_language"], "de")
        self.assertEqual(metadata["provider"], "local_whisper")
        self.assertEqual(metadata["source"], "local_whisper")
        self.assertEqual(metadata["timing_precision"], "word")

    def test_invalid_explicit_language_is_rejected(self):
        response = asyncio.run(TranscriptProcessor().generate_whisper_transcript(
            "video", None, language="xx"
        ))
        self.assertFalse(response.content["success"])
        self.assertIn("Unsupported transcription language", response.content["error"])

    def test_speaker_rename_and_merge_propagate_to_saved_transcripts_and_chapters(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transcript_dir = root / "transcripts"
            summary_dir = root / "summaries"
            transcript_dir.mkdir()
            summary_dir.mkdir()
            original_processor_transcripts = transcript_module.TRANSCRIPTS_DIR
            original_processor_summaries = transcript_module.SUMMARIES_DIR
            original_version_transcripts = transcript_module.transcript_versions.TRANSCRIPTS_DIR
            original_version_summaries = transcript_module.transcript_versions.SUMMARIES_DIR
            transcript = [
                {"start": 0, "duration": 2, "text": "Hello", "speaker": "SPEAKER_00"},
                {"start": 2, "duration": 2, "text": "Again", "speaker": "SPEAKER_01"},
            ]
            chapters = [{
                "timestamp": "00:00", "title": "Speaker 00", "speaker": "SPEAKER_00",
                "sections": [{"timestamp": "00:02", "title": "Speaker 01",
                              "speaker": "SPEAKER_01"}],
            }]
            (transcript_dir / "video_whisper.json").write_text(
                json.dumps(transcript), encoding="utf-8"
            )
            (transcript_dir / "video_whisper_meta.json").write_text(
                json.dumps({"speaker_names": {"SPEAKER_00": "Speaker 00",
                                               "SPEAKER_01": "Speaker 01"}}),
                encoding="utf-8",
            )
            (summary_dir / "video.json").write_text(json.dumps(chapters), encoding="utf-8")
            transcript_module.TRANSCRIPTS_DIR = transcript_dir
            transcript_module.SUMMARIES_DIR = summary_dir
            transcript_module.transcript_versions.TRANSCRIPTS_DIR = transcript_dir
            transcript_module.transcript_versions.SUMMARIES_DIR = summary_dir
            try:
                transcript_module.transcript_versions.sync_existing("video")
                entry = transcript_module.transcript_versions.save_version(
                    "video", "transcript", transcript, source="whisper",
                    metadata={"speaker_names": {"SPEAKER_00": "Speaker 00",
                                                "SPEAKER_01": "Speaker 01"}},
                    chapters=chapters,
                )
                processor = TranscriptProcessor()
                asyncio.run(processor.save_speaker_names("video", {
                    "SPEAKER_00": "Lecturer", "SPEAKER_01": "Guest",
                }))
                renamed = json.loads((transcript_dir / "video_whisper.json").read_text())
                self.assertEqual(renamed[0]["speaker_name"], "Lecturer")
                transcript_versions_path = (
                    transcript_dir / "versions" / "video" / f"{entry['id']}.json"
                )
                version_payload = json.loads(transcript_versions_path.read_text())
                self.assertEqual(version_payload["transcript"][0]["speaker_name"], "Lecturer")
                self.assertEqual(
                    version_payload["chapters"][0]["speaker_name"], "Lecturer"
                )
                merged = asyncio.run(processor.save_speaker_names(
                    "video", {"SPEAKER_00": "Lecturer", "SPEAKER_01": "Guest"},
                    {"source": "SPEAKER_01", "target": "SPEAKER_00"},
                ))
                current = json.loads((transcript_dir / "video_whisper.json").read_text())
                saved_chapters = json.loads((summary_dir / "video.json").read_text())
                self.assertEqual([item["speaker"] for item in current],
                                 ["SPEAKER_00", "SPEAKER_00"])
                self.assertEqual(saved_chapters[0]["sections"][0]["speaker"], "SPEAKER_00")
                self.assertEqual(merged["speaker_map"], {"SPEAKER_01": "SPEAKER_00"})
            finally:
                transcript_module.TRANSCRIPTS_DIR = original_processor_transcripts
                transcript_module.SUMMARIES_DIR = original_processor_summaries
                transcript_module.transcript_versions.TRANSCRIPTS_DIR = original_version_transcripts
                transcript_module.transcript_versions.SUMMARIES_DIR = original_version_summaries

    def test_saved_local_transcript_keeps_word_metadata(self):
        class StructuredSRT(str):
            def __new__(cls, value, segments):
                instance = super().__new__(cls, value)
                instance.segments = segments
                return instance

        words = [
            {"word": " Neural", "start": 0.0, "end": 0.4, "probability": 0.9},
            {"word": " network.", "start": 0.4, "end": 1.0, "probability": 0.8},
        ]
        structured = {
            "text": "Neural network.",
            "start": 0.0,
            "end": 1.0,
            "duration": 1.0,
            "words": words,
            "confidence": 0.85,
            "language": "en",
        }
        source = StructuredSRT(
            "1\n00:00:00,000 --> 00:00:01,000\nNeural network.\n\n",
            [structured],
        )

        saved = transcript_module._srt_to_transcript_segments(source)

        self.assertEqual(saved, [{
            "text": "Neural network.",
            "start": 0.0,
            "duration": 1.0,
            "words": [
                {"word": " Neural", "start": 0.0, "end": 0.4, "probability": 0.9},
                {"word": " network.", "start": 0.4, "end": 1.0, "probability": 0.8},
            ],
            "confidence": 0.85,
            "language": "en",
        }])

    def test_unsupported_model_is_rejected(self):
        response = asyncio.run(
            TranscriptProcessor().generate_whisper_transcript(
                "video", None, model="unknown"
            )
        )
        self.assertFalse(response.content["success"])

    def test_invalid_speaker_mode_does_not_stop_a_job(self):
        processor = TranscriptProcessor()
        with mock.patch.object(processor, "_terminate_whisper_process") as terminate:
            for mode in ("quick", None, [], True):
                response = asyncio.run(processor.generate_whisper_transcript(
                    "video", None, force=True, speaker_mode=mode,
                ))
                self.assertFalse(response.content["success"])
                self.assertIn("Unsupported speaker mode", response.content["error"])
            terminate.assert_not_called()

    def test_speaker_mode_is_queued_with_the_existing_transcript(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)), \
                mock.patch.object(transcript_module, "VIDEO_DIR", Path(directory)):
            root = Path(directory)
            (root / "video.mp4").write_bytes(b"video")
            (root / "video_whisper.json").write_text('[{"text":"Hello","start":0,"duration":1}]')
            (root / "video_whisper_meta.json").write_text('{"model":"turbo"}')
            tasks = mock.Mock()
            result = asyncio.run(TranscriptProcessor().generate_whisper_transcript(
                "video", tasks, speakers_only=True, speaker_mode="fast",
            ))
            self.assertTrue(result.content["success"])
            self.assertEqual(tasks.add_task.call_args.args[-1], "fast")
            self.assertEqual(tasks.add_task.call_args.args[5][0]["text"], "Hello")

    def test_online_model_without_key_is_rejected(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            response = asyncio.run(
                TranscriptProcessor().generate_whisper_transcript(
                    "video", None, model="groq:whisper-large-v3-turbo"
                )
            )
        self.assertFalse(response.content["success"])
        self.assertIn("GROQ_API_KEY", response.content["error"])

    def test_online_model_is_used_and_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            original_dir = transcript_module.TRANSCRIPTS_DIR
            transcript_module.TRANSCRIPTS_DIR = Path(directory)

            def fake_cloud(path, model, prompt=None, on_step=None):
                yield [{"text": "Hallo.", "start": 0.0, "duration": 1.5}], 100.0

            try:
                with mock.patch.object(transcript_module, "transcribe_audio_cloud", fake_cloud), \
                        mock.patch.object(transcript_module, "transcribe_audio",
                                          self._unexpected_transcription):
                    processor = TranscriptProcessor()
                    output_path = Path(directory) / "video_whisper.json"
                    processor._process_whisper_transcript_sync(
                        "video", "video.mp4", str(output_path),
                        model="gemini:gemini-2.5-flash",
                    )
                    metadata = processor._public_whisper_metadata("video")
                    transcript = processor._read_transcript("video")
            finally:
                transcript_module.TRANSCRIPTS_DIR = original_dir

        self.assertEqual(transcript[0]["text"], "Hallo.")
        self.assertEqual(metadata["model"], "gemini:gemini-2.5-flash")
        self.assertEqual(metadata["device"], "cloud")
        self.assertIn("Gemini API", metadata["transcription_method"])


class TranscriptProcessorIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_speaker_mode_is_forwarded_to_spawned_worker(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)), \
                mock.patch.object(transcript_module.multiprocessing, "get_context") as context:
            context.return_value.Process.return_value.exitcode = 0
            await TranscriptProcessor().process_whisper_transcript(
                "video", "video.mp4", "transcript.json", speaker_mode="fast",
            )
            arguments = context.return_value.Process.call_args.kwargs
            self.assertIs(arguments["target"], transcript_module._run_whisper_worker)
            self.assertEqual(arguments["args"][-1], "fast")

    async def test_native_worker_crash_becomes_status_error(self):
        class FailedProcess:
            exitcode = -9

            def start(self):
                pass

            def join(self, timeout=None):
                pass

            def is_alive(self):
                return False

        class ProcessContext:
            def Process(self, **kwargs):
                return FailedProcess()

        with tempfile.TemporaryDirectory() as directory:
            original_dir = transcript_module.TRANSCRIPTS_DIR
            original_get_context = transcript_module.multiprocessing.get_context
            transcript_module.TRANSCRIPTS_DIR = Path(directory)
            transcript_module.multiprocessing.get_context = (
                lambda method: ProcessContext()
            )
            try:
                progress_path = Path(directory) / "video_whisper_progress.txt"
                progress_path.write_text("0", encoding="utf-8")
                previous = [{"text": "Previously saved", "start": 0, "duration": 2}]
                backup_path = Path(directory) / "video_whisper_before_speakers.json"
                backup_path.write_text(json.dumps(previous), encoding="utf-8")
                processor = TranscriptProcessor()

                await processor.process_whisper_transcript(
                    "video", "video.mp4", "transcript.json"
                )
                response = await processor.get_whisper_status("video")

                self.assertEqual(response.content["status"], "error")
                self.assertIn("exit code -9", response.content["error"])
                self.assertFalse(progress_path.exists())
                self.assertEqual(
                    json.loads(
                        (Path(directory) / "video_whisper.json").read_text(
                            encoding="utf-8"
                        )
                    ),
                    previous,
                )
                self.assertFalse(backup_path.exists())
            finally:
                transcript_module.TRANSCRIPTS_DIR = original_dir
                transcript_module.multiprocessing.get_context = original_get_context

    def test_forced_retry_can_terminate_active_worker(self):
        class RunningProcess:
            def __init__(self):
                self.alive = True
                self.terminated = False

            def is_alive(self):
                return self.alive

            def terminate(self):
                self.terminated = True
                self.alive = False

            def join(self, timeout=None):
                pass

        process = RunningProcess()
        transcript_module._ACTIVE_WHISPER_PROCESSES["video"] = process

        TranscriptProcessor._terminate_whisper_process("video")

        self.assertTrue(process.terminated)
        self.assertNotIn(
            "video", transcript_module._ACTIVE_WHISPER_PROCESSES
        )

    async def test_replaced_worker_cannot_overwrite_new_job_status(self):
        class ReplacedProcess:
            exitcode = -15

            def start(self):
                pass

            def join(self):
                TranscriptProcessor._terminate_whisper_process("video")
                transcript_module._ACTIVE_WHISPER_PROCESSES["video"] = replacement

            def is_alive(self):
                return False

        replacement = object()
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)), \
                mock.patch.object(transcript_module.multiprocessing, "get_context") as context:
            context.return_value.Process.return_value = ReplacedProcess()
            progress = Path(directory) / "video_whisper_progress.txt"
            progress.write_text("42", encoding="utf-8")
            processor = TranscriptProcessor()
            processor._write_whisper_phase("video", "transcribing")
            try:
                await processor.process_whisper_transcript("video", "video.mp4", "output.json")
                self.assertEqual(progress.read_text(), "42")
                self.assertTrue((Path(directory) / "video_whisper_phase.txt").exists())
                self.assertFalse((Path(directory) / "video_whisper_error.txt").exists())
                self.assertIs(transcript_module._ACTIVE_WHISPER_PROCESSES["video"], replacement)
            finally:
                transcript_module._ACTIVE_WHISPER_PROCESSES.pop("video", None)

    async def test_forced_retry_starts_immediately_after_terminating_worker(self):
        class BackgroundTasks:
            def __init__(self):
                self.tasks = []

            def add_task(self, *args):
                self.tasks.append(args)

        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "VIDEO_DIR", Path(directory)), \
                mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)):
            (Path(directory) / "video.mp4").write_bytes(b"video")
            progress = Path(directory) / "video_whisper_progress.txt"
            progress.write_text("42", encoding="utf-8")
            process = mock.Mock()
            process.is_alive.side_effect = [True, False]
            transcript_module._ACTIVE_WHISPER_PROCESSES["video"] = process
            tasks = BackgroundTasks()
            response = await TranscriptProcessor().generate_whisper_transcript(
                "video", tasks, force=True
            )
            process.terminate.assert_called_once()
            self.assertEqual(len(tasks.tasks), 1)
            self.assertEqual(response.content["phase"], "starting")
            self.assertEqual(progress.read_text(), "0")

    async def test_worker_start_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)), \
                mock.patch.object(transcript_module.multiprocessing, "get_context") as context:
            context.return_value.Process.return_value.start.side_effect = OSError(
                "Cannot start the worker"
            )
            await TranscriptProcessor().process_whisper_transcript(
                "video", "video.mp4", "output.json"
            )
            message = (Path(directory) / "video_whisper_error.txt").read_text()
            self.assertIn("Cannot start the worker", message)
            self.assertNotIn("video", transcript_module._ACTIVE_WHISPER_PROCESSES)

    def test_external_sigterm_has_specific_guidance(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(transcript_module, "TRANSCRIPTS_DIR", Path(directory)):
            TranscriptProcessor()._record_whisper_process_failure("video", -15)
            message = (Path(directory) / "video_whisper_error.txt").read_text()
            self.assertIn("SIGTERM", message)
            self.assertIn("restarted", message)


class HuggingFaceTokenTests(unittest.TestCase):
    def setUp(self):
        self.saved = {
            name: os.environ.pop(name, None)
            for name in ("HUGGINGFACE_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
        }

    def tearDown(self):
        for name, value in self.saved.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value

    def test_hf_token_environment_variable_is_detected(self):
        os.environ["HF_TOKEN"] = " hf_example "
        self.assertEqual(transcript_module.get_huggingface_token(), "hf_example")

    def test_saved_hub_login_is_used_when_environment_is_empty(self):
        hub_module = ModuleType("huggingface_hub")
        hub_module.get_token = lambda: "hf_saved"
        original = sys.modules.get("huggingface_hub")
        sys.modules["huggingface_hub"] = hub_module
        try:
            self.assertEqual(transcript_module.get_huggingface_token(), "hf_saved")
        finally:
            if original is None:
                sys.modules.pop("huggingface_hub", None)
            else:
                sys.modules["huggingface_hub"] = original


class PyannoteCompatibilityTests(unittest.TestCase):
    def test_fast_mode_changes_actual_inference_step_without_gaps(self):
        for mode, expected_step in (("standard", 1.0), ("fast", 5.0)):
            with self.subTest(mode=mode):
                inference = SimpleNamespace(step=1.0, duration=10.0)
                pipeline = mock.Mock(
                    _segmentation=inference, segmentation_step=0.1, embedding_batch_size=32,
                )
                torch_module = ModuleType("torch")
                torch_module.cuda = mock.Mock()
                torch_module.cuda.is_available.return_value = False
                processor = TranscriptProcessor()
                steps = []
                with mock.patch.dict(sys.modules, {"torch": torch_module}), \
                        mock.patch.object(processor, "_load_pyannote_pipeline", return_value=pipeline), \
                        mock.patch.object(processor, "_load_audio_waveform", return_value="full audio"):
                    processor._run_pyannote(object(), "hf", "video.mp4", steps.append, speaker_mode=mode)
                self.assertEqual(inference.step, expected_step)
                self.assertEqual(pipeline.segmentation_step, expected_step / inference.duration)
                self.assertLessEqual(inference.step, inference.duration)
                self.assertEqual(pipeline.call_args.args, ("full audio",))
                self.assertEqual(any("short speaker changes may be less precise" in step for step in steps),
                                 mode == "fast")

    def test_invalid_mode_is_rejected_before_model_loading(self):
        processor = TranscriptProcessor()
        with mock.patch.object(processor, "_load_pyannote_pipeline") as load:
            with self.assertRaisesRegex(ValueError, "Unsupported speaker mode"):
                processor._run_pyannote(object(), "hf", "video.mp4", speaker_mode="quick")
            load.assert_not_called()

    def test_generate_route_passes_speaker_mode_and_defaults_to_fast(self):
        source = Path(__file__).resolve().parents[1] / "main.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        route = next(node for node in tree.body
                     if isinstance(node, ast.AsyncFunctionDef) and node.name == "generate_whisper_transcript")
        route.decorator_list = []
        processor = mock.Mock()
        processor.generate_whisper_transcript = mock.AsyncMock(return_value="response")
        prepare_glossary = mock.AsyncMock(return_value={})
        namespace = {
            "Request": object, "BackgroundTasks": object,
            "json": json, "transcript_processor": processor,
            "_ensure_auto_transcription_glossary": prepare_glossary,
        }
        exec(compile(ast.Module(body=[route], type_ignores=[]), str(source), "exec"), namespace)
        for options, expected in (({"speakers_only": True, "speaker_mode": "standard"}, "standard"), ({}, "fast")):
            request = mock.Mock(json=mock.AsyncMock(return_value=options))
            result = asyncio.run(namespace["generate_whisper_transcript"]("video", request, object()))
            self.assertEqual(result, "response")
            self.assertEqual(processor.generate_whisper_transcript.call_args.kwargs["speaker_mode"], expected)
        prepare_glossary.assert_awaited_once_with("video")

    def test_cpu_embedding_batches_are_bounded_without_changing_gpu_batches(self):
        for gpu, configured, expected in (
            (False, 32, 4), (False, 2, 2), (True, 32, 32),
        ):
            with self.subTest(gpu=gpu, configured=configured):
                torch_module = ModuleType("torch")
                torch_module.cuda = mock.Mock()
                torch_module.cuda.is_available.return_value = gpu
                torch_module.device = mock.Mock(return_value="cuda")
                annotation = object()
                pipeline = mock.Mock(embedding_batch_size=configured)

                def detect(audio, hook):
                    self.assertEqual(audio, "decoded audio")
                    hook("embeddings", total=8, completed=4)
                    return type("Result", (), {"speaker_diarization": annotation})()

                pipeline.side_effect = detect
                steps = []
                processor = TranscriptProcessor()
                with mock.patch.dict(sys.modules, {"torch": torch_module}), \
                        mock.patch.object(processor, "_load_pyannote_pipeline", return_value=pipeline), \
                        mock.patch.object(processor, "_load_audio_waveform", return_value="decoded audio"):
                    result = processor._run_pyannote(object(), "hf", "video.mp4", steps.append)
                self.assertIs(result, annotation)
                self.assertEqual(pipeline.embedding_batch_size, expected)
                self.assertIn(f"Speaker embedding batch size: {expected}", steps)
                self.assertIn("Detecting speakers: embeddings 50% (4/8 batches)", steps)
                if gpu:
                    pipeline.to.assert_called_once_with("cuda")
                else:
                    pipeline.to.assert_not_called()

    def test_uses_token_argument_for_pyannote_4(self):
        calls = []

        class Pipeline4:
            @staticmethod
            def from_pretrained(name, token=None):
                calls.append((name, token))
                return "pipeline"

        self.assertEqual(
            TranscriptProcessor._load_pyannote_pipeline(Pipeline4, "hf"), "pipeline"
        )
        self.assertEqual(calls, [("pyannote/speaker-diarization-3.1", "hf")])

    def test_falls_back_to_use_auth_token_for_pyannote_3(self):
        class Pipeline3:
            @staticmethod
            def from_pretrained(name, use_auth_token=None):
                return f"{name}:{use_auth_token}"

        self.assertEqual(
            TranscriptProcessor._load_pyannote_pipeline(Pipeline3, "hf"),
            "pyannote/speaker-diarization-3.1:hf",
        )


if __name__ == "__main__":
    unittest.main()
