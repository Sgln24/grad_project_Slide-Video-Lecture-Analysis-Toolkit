import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from services import ai_slide_deck_service as slide_service


def _deck_json(anchor_text="photosynthesis produces glucose"):
    return json.dumps({
        "title": "Photosynthesis",
        "slides": [
            {
                "title": f"Concept {index}",
                "bullets": ["A concise point", "Another supported point"],
                "anchor_text": anchor_text,
            }
            for index in range(4)
        ],
    })


class AiSlideDeckServiceTests(unittest.TestCase):
    def test_creates_pdf_with_anchored_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scenes_dir = root / "scenes"
            images_dir = root / "images"
            frame_dir = images_dir / "lecture-1"
            scenes_dir.mkdir()
            frame_dir.mkdir(parents=True)
            (scenes_dir / "lecture-1.json").write_text(
                json.dumps([{"time_seconds": 43.0}]),
                encoding="utf-8",
            )
            Image.new("RGB", (240, 160), color=(30, 80, 120)).save(frame_dir / "0.jpg")
            output_dir = root / "exports" / "lecture-1" / "task-1"
            calls = []

            def complete(provider, model, prompt, temperature, **kwargs):
                calls.append((provider, model, prompt, temperature, kwargs))
                return _deck_json()

            with patch.object(slide_service, "SCENES_DIR", scenes_dir), patch.object(
                slide_service, "FULLSIZE_IMAGES_DIR", images_dir
            ):
                result = slide_service.generate_ai_slide_deck(
                    "lecture-1",
                    [{"start_time": 42.8, "text": "In this lesson, photosynthesis produces glucose."}],
                    [],
                    [],
                    slide_count=4,
                    language="en",
                    include_video_frames=True,
                    output_dir=output_dir,
                    provider_chain=[("gemini", "flash-test")],
                    completion=complete,
                )

            self.assertTrue(result["pdf_path"].read_bytes().startswith(b"%PDF-"))
            self.assertFalse((output_dir / "lecture-slides.pptx").exists())
            self.assertEqual(result["frame_count"], 4)
            self.assertEqual(result["provider"], "gemini")
            self.assertEqual(calls[0][4]["json_output"], True)
            self.assertIn("anchor_text copied verbatim", calls[0][2])
            self.assertIn("Never paraphrase or", calls[0][2])
            self.assertEqual(result["slide_count"], 4)
            self.assertEqual(output_dir.is_dir(), True)

    def test_rejects_unmatched_source_anchor_and_does_not_create_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "exports" / "lecture-1" / "task-2"
            calls = []

            def complete(provider, _model, _prompt, _temperature, **_kwargs):
                _ = (_model, _prompt, _temperature, _kwargs)
                calls.append(provider)
                return _deck_json("text not present in the lecture")

            with self.assertRaisesRegex(RuntimeError, "anchor quote did not match"):
                slide_service.generate_ai_slide_deck(
                    "lecture-1",
                    [{"start": 10, "text": "Photosynthesis uses light energy."}],
                    [],
                    [],
                    slide_count=4,
                    language="en",
                    include_video_frames=False,
                    output_dir=output_dir,
                    provider_chain=[("groq", "first"), ("gemini", "second")],
                    completion=complete,
                )

            self.assertEqual(calls, ["groq", "gemini"])
            self.assertFalse(output_dir.exists())


if __name__ == "__main__":
    unittest.main()
