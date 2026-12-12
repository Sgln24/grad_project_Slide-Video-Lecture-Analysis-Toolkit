import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import cloud_transcribe


class RecommendedModelTests(unittest.TestCase):
    def test_gpu_prefers_local_turbo(self):
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "key"}, clear=True):
            self.assertEqual(cloud_transcribe.recommended_transcription_model(True), "turbo")

    def test_cpu_prefers_groq_then_gemini_then_local(self):
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "g", "GOOGLE_API_KEY": "k"}, clear=True):
            self.assertEqual(
                cloud_transcribe.recommended_transcription_model(False),
                "groq:whisper-large-v3-turbo",
            )
        with mock.patch.dict(os.environ, {"GOOGLE_API_KEY": "k"}, clear=True):
            self.assertEqual(
                cloud_transcribe.recommended_transcription_model(False),
                "gemini:gemini-3.8-flash",
            )
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(cloud_transcribe.recommended_transcription_model(False), "turbo")


class GeminiParsingTests(unittest.TestCase):
    def test_parses_fenced_json_and_clock_times(self):
        text = '```json\n{"segments": [{"start": "0:05", "end": "0:09.5", "text": " Hi. "},' \
               '{"start": 3, "end": 700, "text": "Later"}, {"start": 1, "text": ""}]}\n```'
        segments = cloud_transcribe.parse_gemini_segments(text, 600)
        self.assertEqual(segments[0], {"start": 5.0, "end": 9.5, "text": "Hi."})
        # Out-of-order starts are kept monotonic and ends are clamped to the clip.
        self.assertEqual(segments[1], {"start": 5.0, "end": 600, "text": "Later"})
        self.assertEqual(len(segments), 2)

    def _gemini_modules(self, responses):
        client = mock.Mock()
        client.models.generate_content.side_effect = [
            SimpleNamespace(text=text) for text in responses
        ]
        google = ModuleType("google")
        genai = ModuleType("google.genai")
        genai.Client = mock.Mock(return_value=client)
        types = ModuleType("google.genai.types")
        types.Part = SimpleNamespace(from_bytes=mock.Mock(return_value="audio"))
        types.GenerateContentConfig = mock.Mock(side_effect=lambda **kwargs: kwargs)
        google.genai = genai
        genai.types = types
        return client, {
            "google": google, "google.genai": genai, "google.genai.types": types,
        }

    def test_schema_and_retry_recover_malformed_json(self):
        client, modules = self._gemini_modules([
            '{"segments": [{bad}',
            '{"segments": [{"start": 0, "end": 2, "text": "Hello"}]}',
        ])
        steps = []
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.object(Path, "read_bytes", return_value=b"audio"):
            result = cloud_transcribe._transcribe_gemini_chunk(
                "audio.mp3", "gemini-test", "key", 10, on_step=steps.append
            )
        self.assertEqual(result, [{"start": 0.0, "end": 2.0, "text": "Hello"}])
        self.assertEqual(client.models.generate_content.call_count, 2)
        config = client.models.generate_content.call_args.kwargs["config"]
        self.assertEqual(config["response_schema"], cloud_transcribe.GEMINI_TRANSCRIPT_SCHEMA)
        self.assertIn("retrying", steps[0])

    def test_gemini_prompt_is_limited_and_response_language_is_kept(self):
        client, modules = self._gemini_modules([
            '{"language": "en", "segments": [{"start": 0, "end": 1, "text": "Hi"}]}'
        ])
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.object(Path, "read_bytes", return_value=b"audio"):
            result = cloud_transcribe._transcribe_gemini_chunk(
                "audio.mp3", "gemini-test", "key", 10,
                prompt="x" * 800 + "OVERFLOW", language="de",
            )

        instructions = client.models.generate_content.call_args.kwargs["contents"][1]
        self.assertIn("x" * 800, instructions)
        self.assertNotIn("OVERFLOW", instructions)
        self.assertIn("spoken-language code is de", instructions)
        self.assertEqual(result[0]["language"], "de")

    def test_invalid_json_after_retry_fails_without_partial_transcript(self):
        client, modules = self._gemini_modules(["{bad", "{bad"])
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.object(Path, "read_bytes", return_value=b"audio"):
            with self.assertRaisesRegex(RuntimeError, "unreadable transcript after retry"):
                cloud_transcribe._transcribe_gemini_chunk(
                    "audio.mp3", "gemini-test", "key", 10
                )
        self.assertEqual(client.models.generate_content.call_count, 2)


class CloudTranscriptionTests(unittest.TestCase):
    def test_chunk_ranges_overlap_without_exceeding_chunk_limit(self):
        self.assertEqual(
            cloud_transcribe._chunk_ranges(1500, 1200),
            [(0.0, 1200), (1198.0, 1500)],
        )

    def test_parts_are_offset_and_report_progress(self):
        calls = []

        def fake_chunk(audio_path, api_model, api_key, prompt=None, on_step=None):
            calls.append((api_model, api_key, prompt))
            return [{"start": 1.0, "end": 3.5, "text": "Hello."}]

        steps = []
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "secret"}, clear=True), \
                mock.patch.object(
                    cloud_transcribe, "select_media_with_audio",
                    return_value="video.mp4",
                ), \
                mock.patch.object(cloud_transcribe, "media_duration", return_value=1500), \
                mock.patch.object(cloud_transcribe, "extract_audio_chunk"), \
                mock.patch.object(cloud_transcribe, "_transcribe_groq_chunk", fake_chunk):
            results = list(cloud_transcribe.transcribe_audio_cloud(
                "video.mp4", "groq:whisper-large-v3-turbo", "SAP Fiori", on_step=steps.append
            ))

        self.assertIn("Part 2/2: extracting audio with ffmpeg", steps)
        self.assertTrue(any("Part 1/2: Groq returned 1 segments" in step for step in steps))

        self.assertEqual(calls, [("whisper-large-v3-turbo", "secret", "SAP Fiori")] * 2)
        self.assertEqual(results[0][0], [{"text": "Hello.", "start": 1.0, "duration": 2.5}])
        self.assertEqual(results[1][0][0]["start"], 1199.0)
        self.assertEqual([round(progress) for _, progress in results], [80, 100])

    def test_repeated_words_in_overlapping_boundary_are_removed(self):
        calls = []

        def fake_chunk(audio_path, api_model, api_key, prompt=None, on_step=None):
            calls.append(audio_path)
            if len(calls) == 1:
                return [{
                    "start": 1196.0,
                    "end": 1200.0,
                    "text": "We study neural networks",
                }]
            return [{
                "start": 0.2,
                "end": 2.2,
                "text": "neural networks in practice",
            }]

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "secret"}, clear=True), \
                mock.patch.object(
                    cloud_transcribe, "select_media_with_audio",
                    return_value="video.mp4",
                ), \
                mock.patch.object(cloud_transcribe, "media_duration", return_value=1500), \
                mock.patch.object(cloud_transcribe, "extract_audio_chunk"), \
                mock.patch.object(cloud_transcribe, "_transcribe_groq_chunk", fake_chunk):
            results = list(cloud_transcribe.transcribe_audio_cloud(
                "video.mp4", "groq:whisper-large-v3-turbo"
            ))

        self.assertEqual(results[0][0][0]["text"], "We study neural networks")
        self.assertEqual(results[1][0][0]["text"], "in practice")
        self.assertAlmostEqual(results[1][0][0]["start"], 1199.2)
        self.assertAlmostEqual(results[1][0][0]["duration"], 1.0)
        self.assertEqual(
            " ".join(
                item["text"]
                for chunk, _ in results
                for item in chunk
            ),
            "We study neural networks in practice",
        )

    def test_groq_word_timing_language_and_confidence_are_preserved(self):
        client = mock.Mock()
        client.audio.transcriptions.create.return_value = SimpleNamespace(
            language="en",
            segments=[SimpleNamespace(
                start=0.0,
                end=1.0,
                text="Hello.",
                words=[SimpleNamespace(
                    word="Hello.",
                    start=0.0,
                    end=1.0,
                    probability=0.9,
                )],
            )],
        )
        openai_module = ModuleType("openai")
        openai_module.OpenAI = mock.Mock(return_value=client)
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "audio.mp3"
            audio_path.write_bytes(b"audio")
            with mock.patch.dict(sys.modules, {"openai": openai_module}):
                result = cloud_transcribe._transcribe_groq_chunk(
                    audio_path, "whisper-test", "key"
                )

        options = client.audio.transcriptions.create.call_args.kwargs
        self.assertEqual(options["timestamp_granularities"], ["segment", "word"])
        self.assertEqual(result[0]["language"], "en")
        self.assertEqual(result[0]["words"], [{
            "word": "Hello.",
            "start": 0.0,
            "end": 1.0,
            "probability": 0.9,
        }])
        self.assertEqual(result[0]["confidence"], 0.9)

    def test_explicit_language_is_sent_to_groq_and_recorded(self):
        client = mock.Mock()
        client.audio.transcriptions.create.return_value = SimpleNamespace(
            language="en",
            segments=[SimpleNamespace(start=0, end=1, text="Guten Tag")],
        )
        openai_module = ModuleType("openai")
        openai_module.OpenAI = mock.Mock(return_value=client)
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "audio.mp3"
            audio_path.write_bytes(b"audio")
            with mock.patch.dict(sys.modules, {"openai": openai_module}):
                result = cloud_transcribe._transcribe_groq_chunk(
                    audio_path, "whisper-test", "key", language="de"
                )
        options = client.audio.transcriptions.create.call_args.kwargs
        self.assertEqual(options["language"], "de")
        self.assertEqual(result[0]["language"], "de")

    def test_missing_key_is_reported(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY"):
                list(cloud_transcribe.transcribe_audio_cloud(
                    "video.mp4", "groq:whisper-large-v3"
                ))

    def test_rate_limits_are_retried(self):
        attempts = []

        def flaky():
            attempts.append(1)
            if len(attempts) < 2:
                raise RuntimeError("Error code: 429 rate limit reached")
            return "ok"

        steps = []
        with mock.patch.object(cloud_transcribe.time, "sleep"):
            self.assertEqual(cloud_transcribe._with_retries(flaky, "Groq", steps.append), "ok")
        self.assertEqual(len(attempts), 2)
        self.assertIn("429 rate limit", steps[0])

    def test_audio_extraction_surfaces_ffmpeg_error(self):
        error = subprocess.CalledProcessError(
            234, ["ffmpeg"], stderr="Stream map '0:a:0' matches no streams."
        )
        with mock.patch.object(
                cloud_transcribe.subprocess, "run", side_effect=error
            ), mock.patch.object(
                cloud_transcribe, "media_executable", return_value="/usr/bin/ffmpeg"
            ):
            with self.assertRaisesRegex(RuntimeError, "matches no streams"):
                cloud_transcribe.extract_audio_chunk(
                    "video-only.webm", "output.mp3", 0, 10
                )


if __name__ == "__main__":
    unittest.main()
