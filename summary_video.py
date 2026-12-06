"""Render short, captioned video summaries from saved lecture analysis."""
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

from ffmpeg_tools import media_executable
from project_paths import EXPORTS_DIR, FULLSIZE_IMAGES_DIR, SCENES_DIR, SUMMARIES_DIR

VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
FRAME_SECONDS = 6
MAX_CARDS = 6


def video_path(video_id, cache_key):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", video_id or ""):
        raise ValueError("Invalid video ID.")
    if not re.fullmatch(r"[a-f0-9]{32}", cache_key or ""):
        raise ValueError("Invalid summary video key.")
    return EXPORTS_DIR / "summary-videos" / video_id / f"{cache_key}.mp4"


def _text_chunks(text, limit=220):
    sentences = re.split(r"(?<=[.!?؟])\s+", " ".join(text.split()))
    chunks = []
    current = ""
    for sentence in sentences:
        words = sentence.split()
        while words:
            candidate = " ".join([current, words[0]]).strip()
            if len(candidate) > limit and current:
                chunks.append(current)
                current = ""
                continue
            current = candidate
            words.pop(0)
        if current and len(current) >= limit:
            chunks.append(current)
            current = ""
    if current:
        chunks.append(current)
    return chunks


def _storyboard(summary, chapters):
    overview = _text_chunks(summary)
    cards = [
        {"title": "Lecture overview" if index == 0 else "Overview continued", "text": text}
        for index, text in enumerate(overview[:2 if chapters else MAX_CARDS])
    ]
    for chapter in chapters:
        if len(cards) >= MAX_CARDS:
            break
        if not isinstance(chapter, dict):
            continue
        title = chapter.get("title")
        text = chapter.get("summary")
        if isinstance(title, str) and title.strip() and isinstance(text, str) and text.strip():
            cards.append({"title": title.strip(), "text": text.strip()})
    if not cards:
        raise ValueError("The saved overview does not contain text for a summary video.")
    return cards


def _font_path():
    configured = os.environ.get("LECTURESEEK_VIDEO_FONT")
    candidates = [
        configured,
        os.environ.get("WINDIR", "C:/Windows") + "/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise RuntimeError(
        "A Unicode font is required to render the summary video. Install DejaVu Sans "
        "or set LECTURESEEK_VIDEO_FONT to a font file."
    )


def _visual_text(text):
    if not any("\u0590" <= character <= "\u08ff" for character in text):
        return text
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
    except ImportError as error:
        raise RuntimeError(
            "Arabic text rendering requires arabic-reshaper and python-bidi; install the declared requirements."
        ) from error
    return get_display(arabic_reshaper.reshape(text))


def _wrap_text(text, font, draw, width):
    lines = []
    line = ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and draw.textlength(_visual_text(candidate), font=font) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    if len(lines) > 6:
        lines = lines[:5] + [lines[5].rstrip(" .") + "..."]
    return [_visual_text(item) for item in lines]


def _background(image_path):
    if image_path and image_path.is_file():
        with Image.open(image_path) as source:
            image = ImageOps.fit(source.convert("RGB"), (VIDEO_WIDTH, VIDEO_HEIGHT))
        return ImageEnhance.Brightness(image.filter(ImageFilter.GaussianBlur(12))).enhance(0.28)
    image = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT))
    draw = ImageDraw.Draw(image)
    for y in range(VIDEO_HEIGHT):
        blend = y / VIDEO_HEIGHT
        color = (int(23 + 20 * blend), int(37 + 13 * blend), int(66 + 32 * blend))
        draw.line((0, y, VIDEO_WIDTH, y), fill=color)
    return image


def _render_card(card, image_path, output):
    image = _background(image_path).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle((56, 55, 1224, 665), radius=28, fill=(8, 15, 30, 218))
    image = Image.alpha_composite(image, overlay).convert("RGB")
    draw = ImageDraw.Draw(image)
    font_path = _font_path()
    label_font = ImageFont.truetype(font_path, 22)
    title_font = ImageFont.truetype(font_path, 46)
    body_font = ImageFont.truetype(font_path, 34)
    title = _visual_text(card["title"])
    rtl = any("\u0590" <= character <= "\u08ff" for character in card["title"])
    align = "right" if rtl else "left"
    x = 1160 if rtl else 120
    draw.text((x, 102), "LECTURE SUMMARY", font=label_font, fill=(125, 211, 252), anchor="ra" if rtl else "la")
    draw.text((x, 165), title, font=title_font, fill=(255, 255, 255), anchor="ra" if rtl else "la")
    lines = _wrap_text(card["text"], body_font, draw, 1040)
    draw.multiline_text(
        (x, 270), "\n".join(lines), font=body_font, fill=(238, 242, 250),
        spacing=18, align=align, anchor="ra" if rtl else "la",
    )
    image.save(output, format="JPEG", quality=90, optimize=True)


def _read_optional_list(path, label):
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not read saved {label}: {error}") from error
    if not isinstance(data, list):
        raise ValueError(f"Saved {label} must be a list.")
    return data


def _scene_images(video_id):
    scenes = _read_optional_list(SCENES_DIR / f"{video_id}.json", "slide detections")
    return [
        path for index, scene in enumerate(scenes)
        if isinstance(scene, dict)
        for path in [FULLSIZE_IMAGES_DIR / video_id / f"{index}.jpg"]
        if path.is_file()
    ]


def _chapter_path(video_id, language):
    if language not in ("", "en", "de", "ar", "pl"):
        raise ValueError("Unsupported transcript language.")
    if language:
        return SUMMARIES_DIR / f"{video_id}_summary_{language}.json"
    return SUMMARIES_DIR / f"{video_id}.json"


def _prepare(video_id, summary, language):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", video_id or ""):
        raise ValueError("Invalid video ID.")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Generate a video summary before creating the short video.")
    chapter_data = _read_optional_list(_chapter_path(video_id, language), "chapter summaries")
    chapters = [
        item for item in chapter_data
        if isinstance(item, dict) and isinstance(item.get("title"), str)
        and isinstance(item.get("summary"), str)
    ]
    cards = _storyboard(summary.strip(), chapters)
    scenes = _scene_images(video_id)
    selected_scenes = [
        scenes[round(index * (len(scenes) - 1) / max(1, len(cards) - 1))] if scenes else None
        for index in range(len(cards))
    ]
    identity = {
        "summary": summary.strip(),
        "language": language,
        "cards": cards,
        "slides": [
            [path.stat().st_size, path.stat().st_mtime_ns] if path else None
            for path in selected_scenes
        ],
    }
    cache_key = hashlib.sha256(
        json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:32]
    return cards, selected_scenes, cache_key


def cache_key(video_id, summary, language):
    return _prepare(video_id, summary, language)[2]


def render_video(video_id, summary, language):
    cards, selected_scenes, cache_key = _prepare(video_id, summary, language)
    output = video_path(video_id, cache_key)
    if output.is_file():
        return output, len(cards) * FRAME_SECONDS
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="lecture-summary-", dir=output.parent) as temporary:
        directory = Path(temporary)
        frame_paths = []
        for index, (card, scene_path) in enumerate(zip(cards, selected_scenes)):
            frame = directory / f"frame-{index:02d}.jpg"
            _render_card(card, scene_path, frame)
            frame_paths.append(frame)

        command = [media_executable("ffmpeg"), "-nostdin", "-y", "-v", "error"]
        for frame in frame_paths:
            command.extend(["-loop", "1", "-framerate", "25", "-t", str(FRAME_SECONDS), "-i", str(frame)])
        filters = [
            f"[{index}:v]scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={VIDEO_WIDTH}:{VIDEO_HEIGHT}:(ow-iw)/2:(oh-ih)/2,setsar=1[v{index}]"
            for index in range(len(frame_paths))
        ]
        inputs = "".join(f"[v{index}]" for index in range(len(frame_paths)))
        filters.append(f"{inputs}concat=n={len(frame_paths)}:v=1:a=0,format=yuv420p[v]")
        command.extend([
            "-filter_complex", ";".join(filters), "-map", "[v]", "-an", "-r", "25",
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-t", str(len(cards) * FRAME_SECONDS),
        ])
        temporary_output = directory / "summary.mp4"
        command.append(str(temporary_output))
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=180, check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Summary video encoding timed out after 180 seconds.") from error
        if result.returncode:
            raise RuntimeError(f"FFmpeg could not create the summary video: {result.stderr[-2000:]}")
        if not temporary_output.is_file() or temporary_output.stat().st_size == 0:
            raise RuntimeError("FFmpeg did not produce the summary video.")
        os.replace(temporary_output, output)
    return output, len(cards) * FRAME_SECONDS
