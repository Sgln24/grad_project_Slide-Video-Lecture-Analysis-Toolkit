import json
import unittest

from schemas import QuizRequest
from services.quiz_service import generate_lecture_quiz


class QuizServiceTests(unittest.TestCase):
    def test_quiz_is_schema_validated_and_anchored_to_matching_transcript(self):
        response_json = json.dumps({
            "questions": [{
                "question": "What does photosynthesis produce?",
                "question_type": "mcq",
                "options": ["Glucose", "Salt", "Protein", "Oxygen only"],
                "correct_answer": "A",
                "explanation": "The lecture states that photosynthesis produces glucose.",
                "anchor_text": "photosynthesis produces glucose",
            }],
        })
        calls = []

        def complete(provider, model, prompt, temperature, **kwargs):
            calls.append((provider, model, prompt, temperature, kwargs))
            return response_json

        request = QuizRequest(
            video_id="lecture-1",
            question_count=1,
            question_types=["mcq"],
        )
        quiz = generate_lecture_quiz(
            request,
            [{"start": 42.8, "text": "In this lesson, photosynthesis produces glucose."}],
            [],
            provider_chain=[("gemini", "flash-test")],
            completion=complete,
        )

        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0][4]["json_output"])
        self.assertIn('"anchor_text"', calls[0][2])
        self.assertEqual(quiz.questions[0].timestamp_start, 42.8)
        self.assertEqual(quiz.questions[0].timestamp_formatted, "00:42")
        self.assertEqual(quiz.questions[0].source_type, "transcript")
        self.assertEqual(quiz.questions[0].options[0].option_id, "A")

    def test_chapter_scope_rejects_unscoped_timestamp_anchors(self):
        request = QuizRequest(
            video_id="lecture-1",
            question_count=1,
            question_types=["true_false"],
            chapter_scope=["Chapter 2"],
            chapters=[
                {"timestamp": "00:00", "title": "Chapter 1"},
                {"timestamp": "00:20", "title": "Chapter 2"},
            ],
        )
        output = json.dumps({
            "questions": [{
                "question": "Is the claim true?",
                "question_type": "true_false",
                "options": [],
                "correct_answer": "True",
                "explanation": "The lecture supports this claim.",
                "anchor_text": "the lecture supports this claim",
            }],
        })

        def complete(_provider, _model, _prompt, _temperature, **_kwargs):
            _ = (_provider, _model, _prompt, _temperature, _kwargs)
            return output

        quiz = generate_lecture_quiz(
            request,
            [{"start": 25, "text": "The lecture supports this claim."}],
            [],
            provider_chain=[("groq", "test-model")],
            completion=complete,
        )

        self.assertEqual(quiz.chapter_scope, ["Chapter 2"])
        self.assertEqual(quiz.questions[0].timestamp_start, 25)

    def test_slide_ocr_anchor_uses_ocr_timestamp_and_source(self):
        request = QuizRequest(
            video_id="lecture-1",
            question_count=1,
            question_types=["short_answer"],
        )
        output = json.dumps({
            "questions": [{
                "question": "Which formula appears on the slide?",
                "question_type": "short_answer",
                "options": [],
                "correct_answer": "E equals mc squared",
                "explanation": "The slide presents this formula.",
                "anchor_text": "The formula is E equals mc squared",
            }],
        })

        def complete(_provider, _model, _prompt, _temperature, **_kwargs):
            _ = (_provider, _model, _prompt, _temperature, _kwargs)
            return output

        quiz = generate_lecture_quiz(
            request,
            [],
            [{
                "timestamp": "00:20",
                "time_seconds": 18.5,
                "text": "The formula is E equals mc squared.",
            }],
            provider_chain=[("gemini", "flash-test")],
            completion=complete,
        )

        self.assertEqual(quiz.questions[0].timestamp_start, 18.5)
        self.assertEqual(quiz.questions[0].timestamp_formatted, "00:18")
        self.assertEqual(quiz.questions[0].source_type, "slide_ocr")

    def test_malformed_provider_output_falls_back_to_next_configured_provider(self):
        request = QuizRequest(
            video_id="lecture-1",
            question_count=1,
            question_types=["short_answer"],
        )
        outputs = iter([
            '{"questions":[]}',
            json.dumps({
                "questions": [{
                    "question": "What is the key idea?",
                    "question_type": "short_answer",
                    "options": [],
                    "correct_answer": "The key idea",
                    "explanation": "The transcript names this idea.",
                    "anchor_text": "the transcript names this idea",
                }],
            }),
        ])
        calls = []

        def complete(provider, _model, _prompt, _temperature, **_kwargs):
            _ = (_model, _prompt, _temperature, _kwargs)
            calls.append(provider)
            return next(outputs)

        quiz = generate_lecture_quiz(
            request,
            [{"start": 3, "text": "The transcript names this idea."}],
            [],
            provider_chain=[("groq", "first"), ("gemini", "second")],
            completion=complete,
        )

        self.assertEqual(calls, ["groq", "gemini"])
        self.assertEqual(quiz.provider, "gemini")

    def test_all_provider_failures_report_a_safe_validation_reason(self):
        request = QuizRequest(
            video_id="lecture-1",
            question_count=1,
            question_types=["short_answer"],
        )
        output = json.dumps({
            "questions": [{
                "question": "What is the key idea?",
                "question_type": "short_answer",
                "options": [],
                "correct_answer": "The key idea",
                "explanation": "The transcript names this idea.",
                "anchor_text": "quote absent from the source",
            }],
        })

        def complete(_provider, _model, _prompt, _temperature, **_kwargs):
            _ = (_provider, _model, _prompt, _temperature, _kwargs)
            return output

        with self.assertRaisesRegex(RuntimeError, "anchor quote was not found"):
            generate_lecture_quiz(
                request,
                [{"start": 3, "text": "The transcript names this idea."}],
                [],
                provider_chain=[("groq", "test-model")],
                completion=complete,
            )


if __name__ == "__main__":
    unittest.main()
