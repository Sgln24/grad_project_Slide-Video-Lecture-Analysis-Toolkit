import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fusion import (
    FusionValidationError,
    MAX_DOCUMENT_BYTES,
    MAX_VIDEO_SOURCES,
    ensure_groq_available,
    run_local_fusion,
    validate_fusion_inputs,
)


class FakeUploadFile:
    def __init__(self, filename, payload):
        self.filename = filename
        self._payload = payload

    def read(self):
        return self._payload


class LocalFusionTests(unittest.TestCase):
    def _upload(self, filename, text):
        return FakeUploadFile(filename, text.encode("utf-8"))

    def test_five_video_limit_is_enforced(self):
        with self.assertRaisesRegex(FusionValidationError, "at most 5 video sources"):
            validate_fusion_inputs(video_sources=[f"video-{index}" for index in range(MAX_VIDEO_SOURCES + 1)])

    def test_aggregate_uploaded_document_limit_is_enforced(self):
        payload = b"x" * (MAX_DOCUMENT_BYTES + 1)
        file_obj = FakeUploadFile("large.txt", payload)
        with self.assertRaisesRegex(FusionValidationError, "20 MB|20 MB limit"):
            validate_fusion_inputs(uploaded_files=[file_obj])

    def test_unsupported_and_corrupted_document_is_rejected(self):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as handle:
            handle.write(b"not a real pdf")
            path = Path(handle.name)
        try:
            with self.assertRaisesRegex(FusionValidationError, "Unsupported or corrupted document"):
                validate_fusion_inputs(uploaded_files=[FakeUploadFile(path.name, path.read_bytes())])
        finally:
            path.unlink(missing_ok=True)

    def test_groq_requires_an_api_key_only_when_selected(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY"):
                ensure_groq_available()

    def test_run_local_fusion_creates_pptx_and_pdf(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = self._upload("notes.txt", "This lecture explains machine learning and neural networks.")
            result = run_local_fusion(
                video_sources=["lecture-a", "lecture-b"],
                uploaded_files=[payload],
                output_dir=Path(directory),
            )
            pptx = Path(result["artifacts"]["pptx"])
            pdf = Path(result["artifacts"]["pdf"])
            self.assertTrue(pptx.exists())
            self.assertTrue(pdf.exists())
            self.assertGreater(len(result["relationships"]), 0)
            self.assertEqual(result["local_model"]["runtime"], "Local synthesis")
            self.assertFalse(result["used_cloud_fallback"])

    def test_groq_is_called_only_with_consent(self):
        payload = self._upload("notes.txt", "This lecture explains machine learning and neural networks.")
        with patch("fusion.ensure_groq_available"), \
                patch("fusion._cloud_narrative", return_value=["Unified narrative"]) as narrative, \
                patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}, clear=False), \
                tempfile.TemporaryDirectory() as directory:
            result = run_local_fusion(
                uploaded_files=[payload], allow_cloud_fallback=True, output_dir=Path(directory)
            )
        narrative.assert_called_once()
        self.assertEqual(result["local_model"]["runtime"], "Groq")
        self.assertTrue(result["used_cloud_fallback"])


if __name__ == "__main__":
    unittest.main()
