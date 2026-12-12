import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import embeddings


class CleanTranscriptEmbeddingTests(unittest.TestCase):
    def test_relationships_use_cleaned_text_without_changing_saved_transcript(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transcript_dir = root / "transcripts"
            scenes_dir = root / "scenes"
            transcript_dir.mkdir()
            scenes_dir.mkdir()
            original = [{
                "text": "Um, the the model works.",
                "start": 2.5,
                "duration": 1.75,
                "scene_indices": [3],
                "rag_citations": [{"scene_index": 3}],
            }]
            transcript_path = transcript_dir / "lecture_whisper.json"
            transcript_path.write_text(json.dumps(original), encoding="utf-8")
            (scenes_dir / "lecture.json").write_text("[]", encoding="utf-8")
            captured = []

            def capture_sentences(transcript):
                captured.extend(transcript)
                return [{"text": transcript[0]["text"], "start": transcript[0]["start"]}]

            with mock.patch.object(embeddings, "TRANSCRIPTS_DIR", transcript_dir), \
                    mock.patch.object(embeddings, "SCENES_DIR", scenes_dir), \
                    mock.patch.object(
                        embeddings, "extract_sentences_from_transcript",
                        side_effect=capture_sentences,
                    ), \
                    mock.patch.object(embeddings, "extract_text_from_ocr", return_value=[]):
                result = embeddings.build_transcript_ocr_relationships("lecture")

            self.assertEqual(captured[0]["text"], "the model works.")
            self.assertEqual(captured[0]["raw_text"], original[0]["text"])
            self.assertEqual(captured[0]["start"], original[0]["start"])
            self.assertEqual(captured[0]["rag_citations"], original[0]["rag_citations"])
            self.assertEqual(result["transcript_sentences"][0]["text"], "the model works.")
            self.assertEqual(json.loads(transcript_path.read_text(encoding="utf-8")), original)


if __name__ == "__main__":
    unittest.main()
