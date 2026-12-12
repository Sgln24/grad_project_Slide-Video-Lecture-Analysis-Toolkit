import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

import content_edits
import processors.transcript_versions as transcript_versions
import routers.transcript_ai as transcript_ai_routes
from services.transcript_ai import (
    TranscriptAIError,
    convert_spoken_math,
    propose_low_confidence_fixes,
    suggest_transcription_glossary,
)


class FakeGroq:
    def __init__(self, response):
        self.response = response
        self.groq_client = object()
        self.calls = []

    def _refresh_clients(self):
        return None

    def _complete(self, *args):
        self.calls.append(args)
        return self.response

    @staticmethod
    def _is_quota_error(error):
        return "429" in str(error) or "quota" in str(error).lower()


class TranscriptAIServicesTests(unittest.TestCase):
    def test_auto_fix_targets_only_low_probability_words_with_slide_context(self):
        processor = FakeGroq(json.dumps({
            "suggestions": [{
                "id": "s0w0",
                "replacement": "theta",
                "reason": "The slide labels the parameter theta.",
            }],
        }))
        transcript = [
            {
                "start": 10,
                "text": "feta equals alpha.",
                "words": [
                    {"word": "feta", "start": 10, "end": 10.3, "probability": 0.3},
                    {"word": "equals", "start": 10.3, "end": 10.7, "probability": 0.98},
                ],
            },
            {"start": 11, "text": "Then theta is updated."},
        ]
        scenes = [{
            "time_seconds": 9,
            "title": "Gradient descent",
            "surya_ocr": {"results": [{"text": "theta = theta - alpha * gradient"}]},
        }]

        suggestions = asyncio.run(propose_low_confidence_fixes(
            processor, transcript, scenes, threshold=0.75,
        ))

        self.assertEqual(len(suggestions), 1)
        self.assertEqual(suggestions[0]["original"], "feta")
        self.assertEqual(suggestions[0]["replacement"], "theta")
        self.assertIn("Then theta is updated", processor.calls[0][2])
        self.assertIn("theta = theta - alpha * gradient", processor.calls[0][2])
        self.assertEqual(processor.calls[0][0:2], ("groq", "openai/gpt-oss-120b"))
        self.assertEqual(transcript[0]["words"][0]["word"], "feta")

    def test_auto_fix_skips_high_confidence_transcripts_without_calling_groq(self):
        processor = FakeGroq("{}")
        transcript = [{
            "start": 0,
            "text": "Gradient descent.",
            "words": [{"word": "Gradient", "start": 0, "end": 1, "probability": 0.95}],
        }]

        self.assertEqual(asyncio.run(propose_low_confidence_fixes(processor, transcript, [])), [])
        self.assertEqual(processor.calls, [])

    def test_auto_fix_reviews_segments_when_confidence_scores_are_unavailable(self):
        processor = FakeGroq(json.dumps({
            "suggestions": [{
                "id": "s0",
                "replacement": "Neural network fundamentals.",
                "reason": "The slide identifies neural networks.",
            }],
        }))
        transcript = [{
            "start": 0,
            "duration": 2,
            "text": "Neuron network fundamentals.",
            "words": [
                {"word": "Neuron", "start": 0, "end": 0.5},
                {"word": " network fundamentals.", "start": 0.5, "end": 2},
            ],
        }]

        suggestions = asyncio.run(propose_low_confidence_fixes(
            processor,
            transcript,
            [{"time_seconds": 0, "title": "Neural network fundamentals"}],
        ))

        self.assertEqual(suggestions[0]["segment_index"], 0)
        self.assertIsNone(suggestions[0]["word_index"])
        self.assertTrue(suggestions[0]["score_unavailable"])
        self.assertEqual(suggestions[0]["replacement"], "Neural network fundamentals.")
        self.assertEqual(len(processor.calls), 1)

    def test_math_conversion_changes_only_exact_phrase_in_cleaned_copy(self):
        processor = FakeGroq(json.dumps({
            "conversions": [{
                "id": "0",
                "spoken": "theta equals theta minus alpha times gradient",
                "latex": r"\theta = \theta - \alpha \nabla",
                "display": "inline",
            }],
        }))
        cleaned = [
            {
                "start": 5,
                "text": "Now, theta equals theta minus alpha times gradient, and we update it.",
            },
            {"start": 8, "text": "We will review the result next."},
        ]
        verbatim = json.loads(json.dumps(cleaned))

        result, status = asyncio.run(convert_spoken_math(processor, cleaned))

        self.assertEqual(status, {"status": "complete", "converted": 1})
        self.assertEqual(
            result[0]["text"],
            r"Now, $\theta = \theta - \alpha \nabla$, and we update it.",
        )
        self.assertEqual(result[1]["text"], verbatim[1]["text"])
        self.assertEqual(verbatim[0]["text"], "Now, theta equals theta minus alpha times gradient, and we update it.")

    def test_math_conversion_is_optional_when_groq_is_not_configured(self):
        class NoGroq(FakeGroq):
            def __init__(self, response):
                super().__init__(response)
                self.groq_client = None

        cleaned = [{"start": 0, "text": "Theta equals alpha times beta."}]
        result, status = asyncio.run(convert_spoken_math(NoGroq("{}"), cleaned))
        self.assertEqual(result[0]["text"], cleaned[0]["text"])
        self.assertEqual(status["status"], "unavailable")
        self.assertIn("GROQ_API_KEY", status["message"])

    def test_ai_glossary_uses_only_verifiable_slide_terms(self):
        processor = FakeGroq(json.dumps({
            "terms": ["golden-section method", "gradient descent", "not on the slide"],
        }))
        result = asyncio.run(suggest_transcription_glossary(
            processor,
            [{"title": "Optimization", "ocr_text": "golden-section method\nGradient descent"}],
        ))

        self.assertEqual(result["terms"], ["golden-section method", "gradient descent"])
        self.assertEqual(result["source"], "auto_ai")
        self.assertIn("golden-section method", processor.calls[0][2])

    def test_ai_glossary_falls_back_to_ocr_terms_without_groq(self):
        class NoGroq(FakeGroq):
            def __init__(self):
                super().__init__("{}")
                self.groq_client = None

        result = asyncio.run(suggest_transcription_glossary(
            NoGroq(),
            [{"title": "Golden-section method", "ocr_text": "Golden-section method"}],
        ))

        self.assertIn("Golden-section method", result["terms"])
        self.assertEqual(result["source"], "ocr_fallback")

class TranscriptAIRouteTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.transcripts = root / "transcripts"
        self.scenes = root / "scenes"
        self.transcripts.mkdir()
        self.scenes.mkdir()
        self.patches = [
            mock.patch.object(content_edits, "TRANSCRIPTS_DIR", self.transcripts),
            mock.patch.object(transcript_versions, "TRANSCRIPTS_DIR", self.transcripts),
            mock.patch.object(transcript_ai_routes, "SCENES_DIR", self.scenes),
            mock.patch.object(transcript_ai_routes, "_resolve_video_id", side_effect=lambda value: value),
        ]
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.app = FastAPI()
        self.app.include_router(transcript_ai_routes.router)
        self.glossary_processor = mock.Mock()
        self.glossary_processor.read_transcription_glossary_entry.return_value = {
            "terms": [],
            "source": "manual",
            "saved": False,
        }
        self.glossary_processor.save_transcription_glossary.return_value = [
            "golden-section method",
        ]
        self.app.state.transcript_processor = self.glossary_processor

    def write_transcript(self, video_id, transcript):
        (self.transcripts / f"{video_id}_whisper.json").write_text(
            json.dumps(transcript), encoding="utf-8",
        )

    def test_auto_fix_endpoint_returns_suggestions_without_changing_saved_transcript(self):
        transcript = [{
            "start": 0,
            "duration": 1,
            "text": "Feta equals theta.",
            "confidence": 0.7,
            "words": [
                {"word": "Feta", "start": 0, "end": 0.4, "probability": 0.3},
                {"word": "equals", "start": 0.4, "end": 0.7, "probability": 0.99},
            ],
        }]
        self.write_transcript("lecture", transcript)
        (self.scenes / "lecture.json").write_text(json.dumps([
            {"time_seconds": 0, "ocr_text": "theta"},
        ]), encoding="utf-8")
        processor = FakeGroq(json.dumps({
            "suggestions": [{"id": "s0w0", "replacement": "theta", "reason": "Slide label"}],
        }))
        self.app.state.summary_processor = processor

        with TestClient(self.app) as client:
            response = client.post("/api/lectures/lecture/transcript/auto-fix", json={
                "threshold": 0.75,
                "source": "whisper",
            })

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()["suggestions"]), 1)
        self.assertEqual(json.loads((self.transcripts / "lecture_whisper.json").read_text()), transcript)

    def test_glossary_suggestion_endpoint_persists_ai_terms_for_transcription(self):
        (self.scenes / "lecture.json").write_text(json.dumps([
            {"title": "Golden-section method", "ocr_text": "golden-section method"},
        ]), encoding="utf-8")
        processor = FakeGroq(json.dumps({"terms": ["golden-section method"]}))
        self.app.state.summary_processor = processor

        with TestClient(self.app) as client:
            response = client.post(
                "/transcription_glossary/lecture/suggest", json={"refresh": False},
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["terms"], ["golden-section method"])
        self.assertEqual(response.json()["source"], "auto_ai")
        self.glossary_processor.save_transcription_glossary.assert_called_once_with(
            "lecture", ["golden-section method"], None, "auto_ai",
        )

    def test_glossary_suggestion_endpoint_does_not_restore_intentionally_cleared_terms(self):
        self.glossary_processor.read_transcription_glossary_entry.return_value = {
            "terms": [],
            "source": "auto_ai_edited",
            "saved": True,
        }
        processor = FakeGroq("{}")
        self.app.state.summary_processor = processor

        with TestClient(self.app) as client:
            response = client.post(
                "/transcription_glossary/lecture/suggest", json={"refresh": False},
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["terms"], [])
        self.assertEqual(response.json()["source"], "auto_ai_edited")
        self.assertEqual(processor.calls, [])

    def test_code_switch_endpoint_preserves_saved_verbatim_transcript(self):
        transcript = [{
            "start": 3,
            "duration": 2,
            "text": "يعني باكبروباجيشن مهم",
        }]
        self.write_transcript("lecture", transcript)
        normalized = [{
            **transcript[0],
            "text": "backpropagation مهم.",
            "code_switch_normalized": True,
        }]
        self.glossary_processor.normalize_code_switching = mock.AsyncMock(return_value={
            "success": True,
            "transcript": normalized,
            "code_switching": {
                "active": True,
                "status": "complete",
                "provider": "groq",
            },
        })
        self.app.state.summary_processor = object()

        with TestClient(self.app) as client:
            response = client.post(
                "/api/lectures/lecture/transcript/normalize-code-switching",
                json={"source": "whisper"},
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["transcript"], normalized)
        self.glossary_processor.normalize_code_switching.assert_awaited_once()
        self.assertEqual(
            json.loads((self.transcripts / "lecture_whisper.json").read_text()),
            transcript,
        )

if __name__ == "__main__":
    unittest.main()
