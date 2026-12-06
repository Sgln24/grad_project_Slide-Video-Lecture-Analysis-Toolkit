import json
import tempfile
import unittest
from pathlib import Path

from evaluate_dataset import boundary_counts, evaluate, text_error_counts


class EvaluationMetricTests(unittest.TestCase):
    def test_boundary_matching_maximizes_matches_within_tolerance(self):
        counts = boundary_counts([16, 21], [10, 20], 6)
        self.assertEqual(counts, {
            "true_positives": 2,
            "false_positives": 0,
            "false_negatives": 0,
        })

    def test_boundary_start_of_video_is_not_counted(self):
        counts = boundary_counts([0, 10], [0, 10.5], 1)
        self.assertEqual(counts["true_positives"], 1)

    def test_word_error_rate_normalizes_case_and_punctuation(self):
        counts = text_error_counts("The lecture starts.", "the lecture start", "word")
        self.assertEqual(counts, {"errors": 1, "reference_units": 3})

    def test_character_error_rate_ignores_whitespace(self):
        counts = text_error_counts("Slide text", "slid text", "character")
        self.assertEqual(counts, {"errors": 1, "reference_units": 9})

    def test_evaluate_reads_project_outputs_and_reports_all_scores(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            scenes_dir = root / "scenes"
            transcripts_dir = root / "transcripts"
            scenes_dir.mkdir()
            transcripts_dir.mkdir()
            (scenes_dir / "lecture.json").write_text(json.dumps([
                {"time_seconds": 0, "yolo_detections": {"success": True, "detections": [
                    {"ocr_text": "Lecture title"},
                ]}},
                {"time_seconds": 10, "surya_ocr": {"success": True, "results": [
                    {"text": "Second slide"},
                ]}},
            ]), encoding="utf-8")
            (transcripts_dir / "lecture_whisper.json").write_text(json.dumps([
                {"text": "Welcome to class.", "start": 0, "duration": 2},
            ]), encoding="utf-8")
            (transcripts_dir / "lecture_embeddings.json").write_text(json.dumps({
                "transcript_to_ocr_relationships": [{
                    "transcript_index": 0,
                    "matches": [{"scene_index": 1}],
                }],
            }), encoding="utf-8")

            report = evaluate(
                {"videos": [{
                    "video_id": "lecture",
                    "ground_truth": {
                        "slide_boundaries_seconds": [10],
                        "transcript": "Welcome to class.",
                        "ocr_by_scene": {"0": "Lecture title", "1": "Second slide"},
                        "retrieval_queries": [{
                            "transcript_index": 0,
                            "relevant_scene_indices": [1],
                        }],
                    },
                }]},
                scenes_dir,
                transcripts_dir,
                "_whisper.json",
                1.0,
                5,
            )

        metrics = report["per_video"][0]["metrics"]
        self.assertEqual(metrics["slide_boundaries"]["f1"], 1.0)
        self.assertEqual(metrics["wer"]["rate"], 0.0)
        self.assertEqual(metrics["ocr_cer"]["rate"], 0.0)
        self.assertEqual(metrics["retrieval"]["precision_at_k"], 0.2)
        self.assertEqual(metrics["retrieval"]["recall"], 1.0)
        self.assertEqual(report["per_video"][0]["warnings"], [])

    def test_missing_predictions_are_reported_and_scored_as_empty(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            scenes_dir = root / "scenes"
            transcripts_dir = root / "transcripts"
            scenes_dir.mkdir()
            transcripts_dir.mkdir()
            report = evaluate(
                {"videos": [{
                    "video_id": "missing",
                    "ground_truth": {
                        "slide_boundaries_seconds": [10],
                        "transcript": "A reference word",
                    },
                }]},
                scenes_dir,
                transcripts_dir,
                "_whisper.json",
                1.0,
                5,
            )
        metrics = report["per_video"][0]["metrics"]
        self.assertEqual(metrics["slide_boundaries"]["recall"], 0.0)
        self.assertEqual(metrics["wer"]["rate"], 1.0)
        self.assertEqual(len(report["per_video"][0]["warnings"]), 2)

    def test_aggregate_retrieval_precision_weights_each_query_equally(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            scenes_dir = root / "scenes"
            transcripts_dir = root / "transcripts"
            scenes_dir.mkdir()
            transcripts_dir.mkdir()
            (transcripts_dir / "good_embeddings.json").write_text(json.dumps({
                "transcript_to_ocr_relationships": [{
                    "transcript_index": 0,
                    "matches": [{"scene_index": 0}],
                }],
            }), encoding="utf-8")
            (transcripts_dir / "empty_embeddings.json").write_text(json.dumps({
                "transcript_to_ocr_relationships": [],
            }), encoding="utf-8")
            references = {"videos": [
                {
                    "video_id": "good",
                    "ground_truth": {"retrieval_queries": [{
                        "transcript_index": 0,
                        "relevant_scene_indices": [0],
                    }]},
                },
                {
                    "video_id": "empty",
                    "ground_truth": {"retrieval_queries": [
                        {"transcript_index": 0, "relevant_scene_indices": [0]},
                        {"transcript_index": 1, "relevant_scene_indices": [1]},
                    ]},
                },
            ]}
            report = evaluate(
                references, scenes_dir, transcripts_dir, "_whisper.json", 1.0, 1
            )

        self.assertAlmostEqual(
            report["aggregate"]["retrieval"]["precision_at_k"], 1 / 3
        )


if __name__ == "__main__":
    unittest.main()
