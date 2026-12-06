import asyncio
import errno
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

import services.slide_generator_service as service


def storyboard(original_slide_index=0):
    return {
        "title": "Lecture recap",
        "slides": [
            {
                "narration_script": "The first idea connects the concepts.",
                "title": "Connecting the ideas",
                "bullet_points": ["First key point", "Second key point"],
                "highlight_concept": "Concept connection",
                "original_slide_index": original_slide_index,
            },
            {
                "narration_script": "The lecture ends with a practical application.",
                "title": "Applying the concept",
                "bullet_points": ["Use the method", "Check the result"],
                "highlight_concept": "Practical application",
                "original_slide_index": None,
            },
        ],
    }


class SlideGeneratorServiceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_storyboard_generation_uses_groq_json_mode_and_validates_slide_indices(self):
        payload = storyboard()
        client = mock.Mock()
        client.chat.completions.create.return_value.choices = [
            mock.Mock(message=mock.Mock(content=json.dumps(payload)))
        ]
        candidates = [{"index": 0, "timestamp": "00:12", "ocr_text": "Main formula"}]

        result = service.generate_storyboard(
            [{"start": 2.0, "text": "The lecture connects two ideas."}],
            [{"title": "Introduction", "summary": "The concepts are related."}],
            "en",
            candidates,
            client=client,
        )

        self.assertEqual(result, payload)
        call = client.chat.completions.create.call_args.kwargs
        self.assertEqual(call["model"], service.GROQ_MODEL_DEFAULT)
        self.assertEqual(call["response_format"], {"type": "json_object"})
        self.assertIn("The lecture connects two ideas.", call["messages"][1]["content"])
        self.assertIn("Main formula", call["messages"][1]["content"])
        self.assertIn("patient, engaging teacher", call["messages"][0]["content"])
        self.assertIn("not someone reading slide bullets aloud", call["messages"][0]["content"])

    def test_storyboard_rejects_an_original_slide_that_was_not_available(self):
        with self.assertRaisesRegex(ValueError, "unavailable original slide"):
            service.validate_storyboard(storyboard(19), {0})

    def test_storyboard_failure_keeps_an_existing_video_untouched(self):
        task_id = "b" * 32
        with mock.patch.object(service, "EXPORTS_DIR", self.root / "exports"):
            _, output_path, _ = service.summary_job_paths("lecture", task_id)
            output_path.parent.mkdir(parents=True)
            output_path.write_bytes(b"previous video")
            client = mock.Mock()
            client.chat.completions.create.side_effect = RuntimeError("model_not_found")

            with self.assertRaisesRegex(RuntimeError, "model_not_found"):
                service.generate_narrated_summary_video(
                    "lecture",
                    task_id,
                    [{"start": 0, "text": "A complete transcript."}],
                    [],
                    "en",
                    client=client,
                )

        self.assertEqual(output_path.read_bytes(), b"previous video")

    def test_move_file_copies_atomically_when_source_is_on_another_filesystem(self):
        source = self.root / "temporary" / "slide.png"
        destination = self.root / "exports" / "slide.png"
        source.parent.mkdir()
        destination.parent.mkdir()
        source.write_bytes(b"slide image")
        replace = service.os.replace

        def cross_device_once(src, dst):
            if Path(src) == source:
                raise OSError(errno.EXDEV, "Invalid cross-device link")
            return replace(src, dst)

        with mock.patch.object(service.os, "replace", side_effect=cross_device_once):
            service._move_file(source, destination)

        self.assertEqual(destination.read_bytes(), b"slide image")
        self.assertFalse(source.exists())

    def test_render_slide_writes_full_hd_dark_slide(self):
        output = self.root / "slide.png"
        service.render_slide(storyboard()["slides"][0], output, "Lecture recap")

        with Image.open(output) as image:
            self.assertEqual(image.size, (1920, 1080))
            self.assertEqual(image.getpixel((100, 100)), (16, 29, 49))

    def test_edge_tts_uses_measured_speaking_rate_without_live_synthesis(self):
        with mock.patch("edge_tts.Communicate") as communicate:
            communicate.return_value.save = mock.AsyncMock()
            asyncio.run(service._save_edge_tts("A teacherly explanation.", "en-US-AriaNeural", self.root / "voice.mp3"))

        communicate.assert_called_once_with(
            text="A teacherly explanation.",
            voice="en-US-AriaNeural",
            rate="-5%",
        )

    def test_narrated_video_manifest_syncs_audio_and_interleaves_source_slide(self):
        task_id = "a" * 32
        exports = self.root / "exports"
        images = self.root / "fullsize"
        scenes = self.root / "scenes"
        original_dir = images / "lecture"
        original_dir.mkdir(parents=True)
        scenes.mkdir()
        original_path = original_dir / "0.jpg"
        Image.new("RGB", (640, 360), "navy").save(original_path)

        with (
            mock.patch.object(service, "EXPORTS_DIR", exports),
            mock.patch.object(service, "FULLSIZE_IMAGES_DIR", images),
            mock.patch.object(service, "SCENES_DIR", scenes),
            mock.patch.object(
                service, "_load_slide_candidates",
                return_value=[{"index": 0, "timestamp": "00:12", "ocr_text": "", "image_path": original_path}],
            ),
            mock.patch.object(service, "generate_storyboard", return_value=storyboard()),
        ):
            async def fake_tts(text, voice, output):
                Path(output).write_bytes(b"mock audio")

            def fake_assemble(visuals, audio_paths, audio_durations, output):
                self.assertEqual(audio_durations, [3.25, 4.1])
                self.assertEqual([item["type"] for item in visuals],
                                 ["ai_slide", "original_slide", "ai_slide"])
                self.assertAlmostEqual(sum(item["duration"] for item in visuals), 7.35)
                Path(output).write_bytes(b"mock mp4")

            with (
                mock.patch.object(service, "_save_edge_tts", side_effect=fake_tts),
                mock.patch.object(service, "_probe_duration", side_effect=[3.25, 4.1, 7.35]),
                mock.patch.object(service, "_assemble_video", side_effect=fake_assemble),
            ):
                result = service.generate_narrated_summary_video(
                    "lecture",
                    task_id,
                    [{"start": 0, "text": "A complete transcript."}],
                    [{"title": "Overview", "summary": "A short chapter summary."}],
                    "en",
                )

        self.assertTrue(Path(result["output_path"]).is_file())
        self.assertTrue(Path(result["manifest_path"]).is_file())
        manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
        first_slide = manifest["slides"][0]
        self.assertEqual(first_slide["audio_duration_seconds"], 3.25)
        self.assertEqual(first_slide["original_slide_index"], 0)
        self.assertEqual([item["type"] for item in first_slide["visuals"]],
                         ["ai_slide", "original_slide"])
        self.assertEqual(manifest["slides"][1]["start_seconds"], 3.25)
        self.assertEqual(manifest["narration_duration_seconds"], 7.35)
        with Image.open(Path(result["output_path"]).parent / "slides" / "slide-01.png") as image:
            self.assertEqual(image.size, (1920, 1080))

    def test_video_path_rejects_path_traversal(self):
        with self.assertRaises(ValueError):
            service.summary_job_paths("../lecture", "a" * 32)
        with self.assertRaises(ValueError):
            service.summary_job_paths("lecture", "../task")

    def test_ffmpeg_assembles_zoom_pan_visuals_with_narration_audio(self):
        try:
            ffmpeg = service.media_executable("ffmpeg")
            ffprobe = service.media_executable("ffprobe")
        except RuntimeError as error:
            self.skipTest(str(error))
        ai_image = self.root / "ai.png"
        original_image = self.root / "original.png"
        audio = self.root / "narration.mp3"
        output = self.root / "summary.mp4"
        Image.new("RGB", (1920, 1080), (15, 30, 55)).save(ai_image)
        Image.new("RGB", (1280, 720), (45, 70, 90)).save(original_image)
        subprocess.run(
            [
                ffmpeg, "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i",
                "anullsrc=r=48000:cl=stereo", "-t", "1.2", "-c:a", "libmp3lame", str(audio),
            ],
            capture_output=True, check=True,
        )
        duration = service._probe_duration(audio)
        visuals = service._visual_segments(
            0, duration, ai_image, original_image, "/ai.png", "/source.png",
        )

        service._assemble_video(visuals, [audio], [duration], output)

        probe = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-show_entries", "stream=codec_type,width,height", "-of", "json", str(output)],
            capture_output=True, text=True, check=True,
        )
        metadata = json.loads(probe.stdout)
        self.assertTrue(output.is_file())
        self.assertTrue(any(stream.get("codec_type") == "audio" for stream in metadata["streams"]))
        video = next(stream for stream in metadata["streams"] if stream.get("codec_type") == "video")
        self.assertEqual((video["width"], video["height"]), (1920, 1080))
        self.assertAlmostEqual(float(metadata["format"]["duration"]), duration, delta=0.15)


if __name__ == "__main__":
    unittest.main()
