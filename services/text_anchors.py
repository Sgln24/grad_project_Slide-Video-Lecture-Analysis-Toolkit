import math
import re
from typing import Any


def parse_timestamp(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) and value >= 0 else None
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        if re.fullmatch(r"\d+(?:\.\d+)?", text):
            seconds = float(text)
            return seconds if math.isfinite(seconds) else None
        parts = text.split(":")
        if len(parts) not in (2, 3):
            return None
        seconds = sum(float(part) * (60 ** position) for position, part in enumerate(reversed(parts)))
        return seconds if math.isfinite(seconds) and seconds >= 0 else None
    except ValueError:
        return None


def format_timestamp(seconds: float) -> str:
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, seconds_part = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds_part:02d}"
    return f"{minutes:02d}:{seconds_part:02d}"


def normalize_source_text(value: str) -> str:
    return re.sub(r"\W+", " ", value.casefold(), flags=re.UNICODE).strip()


def find_source_anchor(anchor: str, segments: list[dict[str, Any]]) -> dict[str, Any] | None:
    normalized_anchor = normalize_source_text(anchor)
    if len(normalized_anchor) < 4:
        return None
    return next(
        (segment for segment in segments if normalized_anchor in segment["normalized"]),
        None,
    )
