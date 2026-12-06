import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from PIL import Image

import summary_video


class SummaryVideoTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ("EXPORTS_DIR", "FULLSIZE_IMAGES_DIR", "SCENES_DIR", "SUMMARIES_DIR"):
            patch = mock.patch.object(summary_video, name, self.root / name.lower())
            patch.start()
            self.addCleanup(patch.stop)
        self.summary = "This lecture introduces a central idea. It explains how the idea is applied."

    def test_storyboard_combines_overview_and_chapter_summaries_with_a_short_limit(self):
        chapters = [
            {"title": f"Chapter {index}", "summary": f"Key point {index}."}
            for index in range(10)
        ]
        cards = summary_video._storyboard(self.summary, chapters)
        self.assertEqual(len(cards), summary_video.MAX_CARDS)
        self.assertEqual(cards[0]["title"], "Lecture overview")
        self.assertIn("central idea", cards[0]["text"])
        self.assertEqual(cards[1]["title"], "Chapter 0")

    def test_render_writes_a_short_mp4_and_reuses_identical_inputs(self):
        def fake_encoder(command, **_kwargs):
            Path(command[-1]).write_bytes(b"rendered mp4")
            return mock.Mock(returncode=0, stderr="")

        with (
            mock.patch.object(summary_video, "_render_card", side_effect=lambda _c, _s, path: Path(path).write_bytes(b"frame")),
            mock.patch.object(summary_video, "media_executable", return_value="ffmpeg"),
            mock.patch.object(summary_video.subprocess, "run", side_effect=fake_encoder) as encoder,
        ):
            output, duration = summary_video.render_video("lecture_1", self.summary, "en")
            self.assertTrue(output.is_file())
            self.assertEqual(output.read_bytes(), b"rendered mp4")
            self.assertEqual(duration, summary_video.FRAME_SECONDS)
            second_output, second_duration = summary_video.render_video("lecture_1", self.summary, "en")

        self.assertEqual(second_output, output)
        self.assertEqual(second_duration, duration)
        encoder.assert_called_once()

    def test_ffmpeg_output_is_a_playable_mp4(self):
        try:
            ffmpeg = summary_video.media_executable("ffmpeg")
            ffprobe = summary_video.media_executable("ffprobe")
        except RuntimeError as error:
            self.skipTest(str(error))
        output, duration = summary_video.render_video("lecture_2", self.summary, "en")
        probe = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(output)],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(duration, summary_video.FRAME_SECONDS)
        self.assertTrue(output.is_file())
        self.assertAlmostEqual(float(probe.stdout.strip()), duration, delta=0.1)

    def test_video_cache_changes_when_saved_chapter_summaries_change(self):
        chapters = summary_video.SUMMARIES_DIR / "lecture.json"
        chapters.parent.mkdir(parents=True)
        chapters.write_text(json.dumps([{"title": "Part one", "summary": "First point."}]), encoding="utf-8")
        first = summary_video.cache_key("lecture", self.summary, "")
        chapters.write_text(json.dumps([{"title": "Part one", "summary": "Updated point."}]), encoding="utf-8")
        second = summary_video.cache_key("lecture", self.summary, "")
        self.assertNotEqual(first, second)

    def test_arabic_card_renders_with_right_to_left_text(self):
        output = self.root / "arabic.jpg"
        summary_video._render_card(
            {"title": "ملخص المحاضرة", "text": "تشرح المحاضرة الفكرة الأساسية وتطبيقاتها."},
            None,
            output,
        )
        with Image.open(output) as image:
            self.assertEqual(image.size, (summary_video.VIDEO_WIDTH, summary_video.VIDEO_HEIGHT))

    def test_invalid_video_ids_and_cache_keys_are_rejected(self):
        for video_id, key in (("../video", "a" * 32), ("video", "not-a-key")):
            with self.subTest(video_id=video_id, key=key), self.assertRaises(ValueError):
                summary_video.video_path(video_id, key)


if __name__ == "__main__":
    unittest.main()
