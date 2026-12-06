import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import routers.quiz as quiz_routes


class QuizRouteTests(unittest.TestCase):
    def test_generate_and_get_quiz_persist_the_video_quiz(self):
        processor = Mock()
        processor._provider_chain.return_value = [("gemini", "flash-test")]
        processor._complete.return_value = json.dumps({
            "questions": [{
                "question": "What does photosynthesis produce?",
                "question_type": "mcq",
                "options": ["Glucose", "Salt", "Protein", "Oxygen only"],
                "correct_answer": "A",
                "explanation": "The transcript says it produces glucose.",
                "anchor_text": "photosynthesis produces glucose",
            }],
        })
        fake_main = types.ModuleType("main")
        fake_main.summary_processor = processor
        fake_main.ocr_processor = types.SimpleNamespace(
            get_ocr_text=AsyncMock(
                return_value=JSONResponse({"success": False, "ocr_results": []})
            )
        )
        app = FastAPI()
        app.include_router(quiz_routes.router)

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(quiz_routes, "QUIZ_DIR", Path(directory)), patch.dict(
                "sys.modules", {"main": fake_main},
            ):
                with TestClient(app) as client:
                    generated = client.post("/quiz/generate", json={
                        "video_id": "lecture-1",
                        "question_count": 1,
                        "question_types": ["mcq"],
                        "transcript_segments": [{
                            "start": 42.8,
                            "text": "In this lesson, photosynthesis produces glucose.",
                        }],
                    })
                    self.assertEqual(generated.status_code, 200, generated.text)
                    self.assertEqual(
                        generated.json()["questions"][0]["timestamp_formatted"],
                        "00:42",
                    )

                    saved = client.get("/quiz/lecture-1")
                    self.assertEqual(saved.status_code, 200, saved.text)
                    self.assertEqual(saved.json(), generated.json())

                    processor._complete.return_value = '{"questions":[]}'
                    failed = client.post("/quiz/generate", json={
                        "video_id": "lecture-1",
                        "question_count": 1,
                        "question_types": ["mcq"],
                        "transcript_segments": [{
                            "start": 42.8,
                            "text": "In this lesson, photosynthesis produces glucose.",
                        }],
                    })
                    self.assertEqual(failed.status_code, 502, failed.text)
                    retained = client.get("/quiz/lecture-1")
                    self.assertEqual(retained.json(), generated.json())

        self.assertEqual(processor._refresh_clients.call_count, 2)
        self.assertEqual(fake_main.ocr_processor.get_ocr_text.await_count, 2)
        fake_main.ocr_processor.get_ocr_text.assert_awaited_with("lecture-1")


if __name__ == "__main__":
    unittest.main()
