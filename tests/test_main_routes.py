import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from fastapi.responses import JSONResponse

import main
import routers.quiz as quiz_routes


class MainPageRouteTests(unittest.TestCase):
    def setUp(self):
        self.lms_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.lms_directory.cleanup)
        self.lms_db_path = Path(self.lms_directory.name) / "lms.sqlite3"
        self.lms_db_patch = patch.object(main.instructor_lms, "DB_PATH", self.lms_db_path)
        self.lms_db_patch.start()
        self.addCleanup(self.lms_db_patch.stop)
        self.addCleanup(main.instructor_lms.dispose_database, self.lms_db_path)
        self.jwt_secret_patch = patch.dict(
            "os.environ", {"LECTURESEEK_JWT_SECRET": "test-secret-key-with-at-least-32-bytes"},
        )
        self.jwt_secret_patch.start()
        self.addCleanup(self.jwt_secret_patch.stop)
        self.client = TestClient(main.app)

    def tearDown(self):
        self.client.close()

    def test_root_serves_landing_page(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("Turn every lecture into a", response.text)
        self.assertIn('href="/workspace"', response.text)
        self.assertNotIn("Paste a YouTube URL", response.text)
        self.assertIn("no-store", response.headers["cache-control"])

    def test_workspace_serves_lecture_tools(self):
        response = self.client.get("/workspace")

        self.assertEqual(response.status_code, 200)
        self.assertIn("Paste a YouTube URL", response.text)
        self.assertNotIn("Turn every lecture into a", response.text)
        self.assertIn("no-store", response.headers["cache-control"])

    def test_ai_tool_pages_are_registered(self):
        for path, title in (
            ("/fusion", "Lecture Fusion"),
            ("/resource-finder", "Resource Finder"),
        ):
            with self.subTest(path=path):
                response = self.client.get(path)

                self.assertEqual(response.status_code, 200)
                self.assertIn(title, response.text)
                self.assertNotIn("{%", response.text)

    def test_lms_auth_routes_are_mounted_and_initialized(self):
        session = self.client.get("/api/lms/session")
        self.assertEqual(session.status_code, 200, session.text)
        self.assertTrue(session.json()["setup_required"])

        setup = self.client.post("/api/lms/auth/setup", json={
            "name": "First Instructor",
            "email": "instructor@example.com",
            "password": "instructor-password-123",
        })
        self.assertEqual(setup.status_code, 200, setup.text)

        login = self.client.post("/api/lms/auth/login", json={
            "email": "instructor@example.com",
            "password": "instructor-password-123",
        })
        self.assertEqual(login.status_code, 200, login.text)
        self.assertEqual(login.json()["user"]["role"], "instructor")

        signup = self.client.post("/api/lms/auth/register", json={
            "name": "New Student",
            "email": "student@example.com",
            "password": "student-password-123",
            "role": "student",
        })
        self.assertEqual(signup.status_code, 200, signup.text)
        self.assertEqual(signup.json()["user"]["role"], "student")

    def test_quiz_generation_is_mounted_and_saved_per_video(self):
        response_json = (
            '{"questions":[{"question":"What does photosynthesis produce?",'
            '"question_type":"mcq","options":["Glucose","Salt","Protein","Oxygen only"],'
            '"correct_answer":"A","explanation":"The transcript says it produces glucose.",'
            '"anchor_text":"photosynthesis produces glucose"}]}'
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(quiz_routes, "QUIZ_DIR", Path(directory)), patch.object(
                main.ocr_processor,
                "get_ocr_text",
                new=AsyncMock(return_value=JSONResponse({"success": False, "ocr_results": []})),
            ), patch.object(
                main.summary_processor,
                "_provider_chain",
                return_value=[("gemini", "flash-test")],
            ), patch.object(
                main.summary_processor, "_complete", return_value=response_json,
            ):
                payload = {
                    "video_id": "lecture-1",
                    "question_count": 1,
                    "question_types": ["mcq"],
                    "transcript_segments": [{
                        "start": 42.8,
                        "text": "In this lesson, photosynthesis produces glucose.",
                    }],
                }
                generated = self.client.post("/quiz/generate", json=payload)
                self.assertEqual(generated.status_code, 200, generated.text)
                self.assertEqual(generated.json()["questions"][0]["timestamp_formatted"], "00:42")

                saved = self.client.get("/quiz/lecture-1")
                self.assertEqual(saved.status_code, 200, saved.text)
                self.assertEqual(saved.json(), generated.json())

    def test_fusion_job_exposes_generated_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(main, "EXPORTS_DIR", Path(directory)):
                def run_fusion(**options):
                    output_dir = options["output_dir"]
                    output_dir.mkdir(parents=True)
                    (output_dir / "fusion_lecture.pptx").write_bytes(b"pptx")
                    (output_dir / "fusion_lecture.pdf").write_bytes(b"pdf")
                    return {
                        "title": "Fused lecture",
                        "sources": [{}, {}],
                        "relationships": [],
                        "local_model": {"runtime": "Local synthesis", "model": "deterministic"},
                    }

                with patch.object(main.fusion_tools, "run_local_fusion", side_effect=run_fusion):
                    response = self.client.post("/fusion_jobs", data={"video_sources": "lecture-a"})

                self.assertEqual(response.status_code, 200, response.text)
                payload = response.json()
                self.assertEqual(payload["source_count"], 2)
                self.assertEqual(
                    self.client.get(payload["pptx_url"]).content,
                    b"pptx",
                )
                self.assertEqual(
                    self.client.get(payload["pdf_url"]).content,
                    b"pdf",
                )

    def test_resource_finder_search_and_paging_api(self):
        page = {"search_id": "search-1", "results": []}
        with patch.object(
            main.resource_finder_tools, "find_resources", return_value={"search_id": "search-1"},
        ) as find_resources, patch.object(
            main.resource_finder_tools, "get_page", return_value=page,
        ) as get_page:
            response = self.client.post(
                "/resource_finder/search",
                data={"topic": "graph theory", "use_llm": "false"},
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json(), page)
            self.assertEqual(find_resources.call_args.kwargs["topic"], "graph theory")
            self.assertFalse(find_resources.call_args.kwargs["allow_cloud_fallback"])

            response = self.client.get(
                "/resource_finder/search-1?offset=10&resource_type=video&platform=YouTube"
                "&difficulty=beginner&language=en",
            )
            self.assertEqual(response.status_code, 200, response.text)
            get_page.assert_called_with(
                "search-1",
                {"type": "video", "platform": "YouTube", "difficulty": "beginner", "language": "en"},
                10,
            )


if __name__ == "__main__":
    unittest.main()
