"""Evaluate LectureSeek outputs against manually annotated reference data.

The evaluator uses only the Python standard library. See the evaluation section
in README.md for the reference JSON format and command-line usage.
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path


def _edit_distance(reference, prediction):
    """Return Levenshtein edit distance using O(min(n, m)) memory."""
    if len(reference) < len(prediction):
        reference, prediction = prediction, reference
    previous = list(range(len(prediction) + 1))
    for row, reference_item in enumerate(reference, start=1):
        current = [row]
        for column, prediction_item in enumerate(prediction, start=1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (reference_item != prediction_item),
            ))
        previous = current
    return previous[-1]


def _normalize_words(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"[^\W_]+(?:['’][^\W_]+)*", normalized, flags=re.UNICODE)


def _normalize_characters(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [character for character in normalized if not character.isspace()]


def text_error_counts(reference, prediction, unit):
    """Return edit and reference-unit counts for WER or CER."""
    if unit == "word":
        reference_units = _normalize_words(reference)
        prediction_units = _normalize_words(prediction)
    elif unit == "character":
        reference_units = _normalize_characters(reference)
        prediction_units = _normalize_characters(prediction)
    else:
        raise ValueError("unit must be 'word' or 'character'")
    return {
        "errors": _edit_distance(reference_units, prediction_units),
        "reference_units": len(reference_units),
    }


def boundary_counts(reference_seconds, prediction_seconds, tolerance_seconds):
    """Match sorted slide transitions one-to-one within the given tolerance."""
    if tolerance_seconds < 0:
        raise ValueError("boundary tolerance must be non-negative")
    reference = sorted(float(value) for value in reference_seconds if float(value) > 0)
    prediction = sorted(float(value) for value in prediction_seconds if float(value) > 0)

    # Dynamic programming maximizes the number of matches, then minimizes their
    # total timing error. A transition can be matched only once.
    rows = len(reference) + 1
    columns = len(prediction) + 1
    scores = [[(0, 0.0) for _ in range(columns)] for _ in range(rows)]
    for row in range(1, rows):
        for column in range(1, columns):
            best = max(
                scores[row - 1][column],
                scores[row][column - 1],
            )
            difference = abs(reference[row - 1] - prediction[column - 1])
            if difference <= tolerance_seconds:
                previous = scores[row - 1][column - 1]
                matched = (previous[0] + 1, previous[1] - difference)
                if matched > best:
                    best = matched
            scores[row][column] = best

    true_positives = scores[-1][-1][0]
    return {
        "true_positives": true_positives,
        "false_positives": len(prediction) - true_positives,
        "false_negatives": len(reference) - true_positives,
    }


def _boundary_metrics(counts):
    true_positives = counts["true_positives"]
    false_positives = counts["false_positives"]
    false_negatives = counts["false_negatives"]
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    f1_denominator = 2 * true_positives + false_positives + false_negatives
    return {
        **counts,
        "precision": (
            true_positives / precision_denominator
            if precision_denominator else None
        ),
        "recall": true_positives / recall_denominator if recall_denominator else None,
        "f1": 2 * true_positives / f1_denominator if f1_denominator else None,
    }


def _error_rate(counts):
    reference_units = counts["reference_units"]
    return {
        **counts,
        "rate": counts["errors"] / reference_units if reference_units else None,
    }


def _read_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _read_prediction(path, default, warnings, label):
    if not path.exists():
        warnings.append(f"Missing {label} prediction: {path}")
        return default
    return _read_json(path)


def _scene_ocr_text(scenes):
    texts = {}
    for scene_index, scene in enumerate(scenes):
        pieces = []
        yolo = scene.get("yolo_detections", {})
        if yolo.get("success"):
            pieces.extend(
                detection["ocr_text"].strip()
                for detection in yolo.get("detections", [])
                if detection.get("ocr_text", "").strip()
            )
        surya = scene.get("surya_ocr", {})
        if surya.get("success"):
            pieces.extend(
                result["text"].strip()
                for result in surya.get("results", [])
                if result.get("text", "").strip() and not result.get("matched", False)
            )
        texts[scene_index] = "\n".join(pieces)
    return texts


def _evaluate_retrieval(queries, relationships, k):
    relationships_by_transcript = {
        relationship.get("transcript_index"): relationship
        for relationship in relationships
    }
    relevant_total = 0
    hits_total = 0
    precision_total = 0.0
    recall_total = 0.0

    for query in queries:
        relevant = {int(index) for index in query["relevant_scene_indices"]}
        if not relevant:
            continue
        relationship = relationships_by_transcript.get(query["transcript_index"], {})
        retrieved = []
        for match in relationship.get("matches", []):
            scene_index = match.get("scene_index")
            if scene_index is not None and scene_index not in retrieved:
                retrieved.append(scene_index)
        top_k = retrieved[:k]
        hits = len(set(top_k) & relevant)
        relevant_total += len(relevant)
        hits_total += hits
        precision_total += hits / k
        recall_total += hits / len(relevant)

    query_count = sum(
        bool(query["relevant_scene_indices"]) for query in queries
    )
    return {
        "queries": query_count,
        "hits": hits_total,
        "relevant_items": relevant_total,
        "precision_at_k": precision_total / query_count if query_count else None,
        "recall": hits_total / relevant_total if relevant_total else None,
        "k": k,
    }


def _validate_references(data):
    if not isinstance(data, dict):
        raise ValueError("Reference JSON root must be an object")
    videos = data.get("videos")
    if not isinstance(videos, list) or not videos:
        raise ValueError("Reference JSON must contain a non-empty 'videos' list")
    seen = set()
    for item in videos:
        if not isinstance(item, dict) or not item.get("video_id"):
            raise ValueError("Each reference entry must have a non-empty 'video_id'")
        if item["video_id"] in seen:
            raise ValueError(f"Duplicate video_id: {item['video_id']}")
        seen.add(item["video_id"])
        if not isinstance(item.get("ground_truth"), dict):
            raise ValueError(f"{item['video_id']} must have a 'ground_truth' object")
    return videos


def evaluate(references, scenes_dir, transcripts_dir, transcript_suffix,
             boundary_tolerance, retrieval_k):
    """Evaluate annotated videos and return a JSON-serializable report."""
    if retrieval_k < 1:
        raise ValueError("retrieval k must be at least 1")
    videos = _validate_references(references)
    per_video = []
    totals = {
        "boundaries": {"true_positives": 0, "false_positives": 0, "false_negatives": 0},
        "wer": {"errors": 0, "reference_units": 0},
        "cer": {"errors": 0, "reference_units": 0},
        "retrieval": {"queries": 0, "hits": 0, "relevant_items": 0, "precision_sum": 0.0},
    }

    for entry in videos:
        video_id = entry["video_id"]
        ground_truth = entry["ground_truth"]
        warnings = []
        scene_path = scenes_dir / f"{video_id}.json"
        transcript_path = transcripts_dir / f"{video_id}{transcript_suffix}"
        embedding_path = transcripts_dir / f"{video_id}_embeddings.json"
        needs_scenes = (
            "slide_boundaries_seconds" in ground_truth
            or "ocr_by_scene" in ground_truth
        )
        scenes = (
            _read_prediction(scene_path, [], warnings, "scene")
            if needs_scenes else []
        )
        transcript_segments = (
            _read_prediction(transcript_path, [], warnings, "transcript")
            if "transcript" in ground_truth else []
        )
        embedding_data = (
            _read_prediction(embedding_path, {}, warnings, "retrieval")
            if "retrieval_queries" in ground_truth else {}
        )
        if not isinstance(scenes, list):
            raise ValueError(f"Scene prediction must be a JSON list: {scene_path}")
        if not isinstance(transcript_segments, list):
            raise ValueError(f"Transcript prediction must be a JSON list: {transcript_path}")

        metrics = {}
        if "slide_boundaries_seconds" in ground_truth:
            predicted_boundaries = [
                scene["time_seconds"] for scene in scenes
                if "time_seconds" in scene
            ]
            counts = boundary_counts(
                ground_truth["slide_boundaries_seconds"],
                predicted_boundaries,
                boundary_tolerance,
            )
            metrics["slide_boundaries"] = _boundary_metrics(counts)
            for key, value in counts.items():
                totals["boundaries"][key] += value

        if "transcript" in ground_truth:
            predicted_transcript = " ".join(
                segment.get("text", "") for segment in transcript_segments
            )
            counts = text_error_counts(
                ground_truth["transcript"], predicted_transcript, "word"
            )
            metrics["wer"] = _error_rate(counts)
            totals["wer"]["errors"] += counts["errors"]
            totals["wer"]["reference_units"] += counts["reference_units"]

        if "ocr_by_scene" in ground_truth:
            reference_ocr = ground_truth["ocr_by_scene"]
            if not isinstance(reference_ocr, dict):
                raise ValueError(f"{video_id} ground_truth.ocr_by_scene must be an object")
            predicted_ocr = _scene_ocr_text(scenes)
            scene_indices = set(reference_ocr) | {str(index) for index in predicted_ocr}
            reference_text = "\n".join(
                str(reference_ocr.get(index, ""))
                for index in sorted(scene_indices, key=int)
            )
            predicted_text = "\n".join(
                predicted_ocr.get(int(index), "")
                for index in sorted(scene_indices, key=int)
            )
            counts = text_error_counts(reference_text, predicted_text, "character")
            metrics["ocr_cer"] = _error_rate(counts)
            totals["cer"]["errors"] += counts["errors"]
            totals["cer"]["reference_units"] += counts["reference_units"]

        if "retrieval_queries" in ground_truth:
            relationships = embedding_data.get("transcript_to_ocr_relationships", [])
            retrieval = _evaluate_retrieval(
                ground_truth["retrieval_queries"], relationships, retrieval_k
            )
            metrics["retrieval"] = retrieval
            totals["retrieval"]["queries"] += retrieval["queries"]
            totals["retrieval"]["hits"] += retrieval["hits"]
            totals["retrieval"]["relevant_items"] += retrieval["relevant_items"]
            if retrieval["precision_at_k"] is not None:
                totals["retrieval"]["precision_sum"] += (
                    retrieval["precision_at_k"] * retrieval["queries"]
                )

        per_video.append({
            "video_id": video_id,
            "metrics": metrics,
            "warnings": warnings,
        })

    aggregate = {"videos_evaluated": len(videos)}
    if any("slide_boundaries" in item["metrics"] for item in per_video):
        aggregate["slide_boundaries"] = _boundary_metrics(totals["boundaries"])
    if any("wer" in item["metrics"] for item in per_video):
        aggregate["wer"] = _error_rate(totals["wer"])
    if any("ocr_cer" in item["metrics"] for item in per_video):
        aggregate["ocr_cer"] = _error_rate(totals["cer"])
    if any("retrieval" in item["metrics"] for item in per_video):
        retrieval = totals["retrieval"]
        aggregate["retrieval"] = {
            "queries": retrieval["queries"],
            "hits": retrieval["hits"],
            "relevant_items": retrieval["relevant_items"],
            "precision_at_k": (
                retrieval["precision_sum"] / retrieval["queries"]
                if retrieval["queries"] else None
            ),
            "recall": (
                retrieval["hits"] / retrieval["relevant_items"]
                if retrieval["relevant_items"] else None
            ),
            "k": retrieval_k,
        }

    return {
        "configuration": {
            "boundary_tolerance_seconds": boundary_tolerance,
            "retrieval_k": retrieval_k,
            "transcript_suffix": transcript_suffix,
        },
        "aggregate": aggregate,
        "per_video": per_video,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate LectureSeek predictions against manually annotated references."
    )
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--scenes-dir", type=Path, default=Path("static/scenes"))
    parser.add_argument("--transcripts-dir", type=Path, default=Path("static/transcripts"))
    parser.add_argument("--transcript-suffix", default="_whisper.json")
    parser.add_argument("--boundary-tolerance", type=float, default=1.0)
    parser.add_argument("--retrieval-k", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    references = _read_json(args.references)
    report = evaluate(
        references,
        args.scenes_dir,
        args.transcripts_dir,
        args.transcript_suffix,
        args.boundary_tolerance,
        args.retrieval_k,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
