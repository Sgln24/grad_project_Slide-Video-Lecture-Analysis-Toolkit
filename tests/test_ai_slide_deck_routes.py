import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import routers.ai_slide_deck as slide_routes


class AiSlideDeckRouteTests(unittest.TestCase):
    def test_requires_consent_and_returns_saved_pdf_url(self):
        processor = Mock()
        processor._provider_chain.return_value = [("gemini", "flash-test")]
        fake_main = types.ModuleType("main")
        fake_main.summary_processor = processor
        fake_main.ocr_processor = types.SimpleNamespace(
            get_ocr_text=AsyncMock(
                return_value=JSONResponse({"success": False, "ocr_results": []})
            )
        )
        app = FastAPI()
        app.include_router(slide_routes.router)
        generated = {
            "title": "Lecture Slides",
            "slide_count": 4,
            "provider": "gemini",
            "model": "flash-test",
            "frame_count": 0,
            "pdf_path": Path("slides.pdf"),
        }

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(slide_routes, "EXPORTS_DIR", Path(directory)), patch.object(
                slide_routes, "generate_ai_slide_deck", return_value=generated
            ) as generate, patch.dict("sys.modules", {"main": fake_main}):
                with TestClient(app) as client:
                    body = {
                        "slide_count": 4,
                        "external_processing_consent": False,
                        "transcript_segments": [{"start": 1, "text": "A lecture fact."}],
                    }
                    denied = client.post(
                        "/lectures/lecture-1/generate-ai-slide-deck",
                        json=body,
                    )
                    self.assertEqual(denied.status_code, 400, denied.text)
                    generate.assert_not_called()

                    body["external_processing_consent"] = True
                    response = client.post(
                        "/lectures/lecture-1/generate-ai-slide-deck",
                        json=body,
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertIn(
                        "/static/exports/ai-slide-decks/lecture-1/",
                        response.json()["pdf_url"],
                    )
                    self.assertNotIn("pptx_url", response.json())
                    self.assertTrue(response.json()["pdf_url"].endswith("/lecture-slides.pdf"))
                    generate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
