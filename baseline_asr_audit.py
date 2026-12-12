"""Read-only baseline diagnostics for ASR; all generated fixtures live in temp dirs."""

import argparse
import json
import re
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

# Tests use the same lightweight stubs so inspection does not load model runtimes.
torch_stub = ModuleType("torch")
torch_stub.cuda = SimpleNamespace(is_available=lambda: False)
sys.modules.setdefault("torch", torch_stub)
whisper_stub = ModuleType("faster_whisper")
whisper_stub.WhisperModel = object
whisper_stub.BatchedInferencePipeline = object
sys.modules.setdefault("faster_whisper", whisper_stub)

import cloud_transcribe
import evaluate_dataset
import transcribe
from processors import transcript_processor


ROOT = Path(__file__).resolve().parent
TRANSCRIPTS = ROOT / "static" / "transcripts"
BASELINE_ID = "06en5XqdPkI"


def heading(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def show_accuracy(references_path):
    heading("1. BASELINE ACCURACY & SPEED")
    if references_path:
        references_path = references_path.resolve()
        started = time.perf_counter()
        report = evaluate_dataset.evaluate(
            evaluate_dataset._read_json(references_path),
            ROOT / "static" / "scenes",
            TRANSCRIPTS,
            "_whisper.json",
            1.0,
            5,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        print(f"Reference set: {references_path}")
        print(f"WER: {report['aggregate'].get('wer', {}).get('rate')}")
        print(f"Evaluation runtime (not ASR runtime): {elapsed_ms:.2f} ms")
        print(f"Report: {json.dumps(report['aggregate'], ensure_ascii=False)}")
    else:
        print("REAL-DATA WER: unavailable (no annotated reference set was found/provided).")
        print("The following evaluator run is a mock regression fixture, NOT model accuracy.")
        expected = "the lecture uses SAP Fiori API"
        predicted = "the lecture uses SAP four API"
        with tempfile.TemporaryDirectory(prefix="baseline_asr_eval_") as temporary:
            temp_root = Path(temporary)
            scenes_dir = temp_root / "scenes"
            transcripts_dir = temp_root / "transcripts"
            scenes_dir.mkdir()
            transcripts_dir.mkdir()
            (transcripts_dir / "mock-sap_whisper.json").write_text(
                json.dumps([{"text": predicted}]), encoding="utf-8"
            )
            references = {"videos": [{
                "video_id": "mock-sap",
                "ground_truth": {"transcript": expected},
            }]}
            started = time.perf_counter()
            report = evaluate_dataset.evaluate(
                references, scenes_dir, transcripts_dir, "_whisper.json", 1.0, 5
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
        wer = report["aggregate"]["wer"]
        print(f"Fixture reference:  {expected}")
        print(f"Fixture prediction: {predicted}")
        print(f"Mock WER: {wer['rate']:.1%} ({wer['errors']} error / {wer['reference_units']} reference words)")
        print(f"Evaluator metric runtime: {elapsed_ms:.3f} ms (not transcription latency)")
        print("Mock term mismatch: Fiori -> four (fixture-only; not an observed ASR error).")
        print("For real WER, rerun with --references PATH_TO_ANNOTATED_EVALUATION_JSON.")

    meta_path = TRANSCRIPTS / f"{BASELINE_ID}_whisper_meta.json"
    steps_path = TRANSCRIPTS / f"{BASELINE_ID}_whisper_steps.jsonl"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    steps = [
        json.loads(line)
        for line in steps_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    saved_time = next(
        (item["message"] for item in steps if "Saving the transcript (total " in item["message"]),
        None,
    )
    audio_ready = next(
        (item["message"] for item in steps if "Audio ready in " in item["message"]),
        None,
    )
    audio_match = re.search(r":\s*(\d+):(\d{2}) of audio", audio_ready or "")
    audio_seconds = (
        int(audio_match.group(1)) * 60 + int(audio_match.group(2))
        if audio_match else None
    )
    print("\nObserved saved run (historical local transcript metadata/log):")
    print(
        f"  id={BASELINE_ID}, model={metadata.get('model')}, "
        f"prompt={metadata.get('prompt')!r}, device={metadata.get('device')}, "
        f"word_timestamps={metadata.get('word_timestamps')}"
    )
    print(f"  audio duration={audio_seconds}s (from saved run log)")
    print(f"  {saved_time or 'No total-runtime message found in saved log.'}")
    if saved_time:
        match = re.search(r"total ([0-9.]+)s", saved_time)
        if match and audio_seconds:
            seconds = float(match.group(1))
            print(f"  observed real-time factor={seconds / audio_seconds:.2f}x")

    transcript_path = TRANSCRIPTS / f"{BASELINE_ID}_whisper.json"
    saved_transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    suspected = (
        ("when I'll lose", "when I lose"),
        ("turn on up based", "churn or not based"),
        ("channel outcome", "churn outcome"),
    )
    print("\nPrompt-empty transcript phrases to verify against source audio/reference:")
    found = 0
    for observed, candidate in suspected:
        for segment in saved_transcript:
            text = segment.get("text", "")
            offset = text.casefold().find(observed.casefold())
            if offset >= 0:
                context = text[max(0, offset - 30):offset + len(observed) + 35]
                print(
                    f"  {segment.get('start', 0):7.3f}s: {context!r} "
                    f"[candidate: {candidate!r}]"
                )
                found += 1
                break
    if not found:
        print("  No configured candidate phrases found.")
    print("  These are candidate errors, not ground-truth-verified misrecognitions.")


def show_timing_loss():
    heading("2. RAW WORD METADATA -> TRANSCRIPT-PROCESSOR OUTPUT")
    raw_words = [
        {"start": 1.0, "end": 1.4, "word": " Neural", "probability": 0.91},
        {"start": 1.4, "end": 1.9, "word": " network", "probability": 0.72},
        {"start": 1.9, "end": 2.4, "word": " works.", "probability": 0.88},
    ]
    print("Raw Whisper-shaped word fixture (the repo test harness uses this schema):")
    print(json.dumps(raw_words, ensure_ascii=False, indent=2))

    srt = transcribe.timestamps_to_srt(raw_words)
    print("SRT emitted by transcribe.timestamps_to_srt:")
    print(srt.rstrip())
    structured = transcribe.word_timestamps_to_segments(raw_words, "en")
    structured_srt = transcribe.TranscriptionSRT(srt, structured)

    with tempfile.TemporaryDirectory(prefix="baseline_asr_audit_") as temporary:
        temp_root = Path(temporary)
        output_path = temp_root / "parsed_transcript.json"
        captured = {}

        def fake_transcription(*args, **kwargs):
            captured.update(kwargs)
            yield structured_srt, 100

        processor = transcript_processor.TranscriptProcessor()
        with (
            mock.patch.object(transcript_processor, "TRANSCRIPTS_DIR", temp_root),
            mock.patch.object(transcript_processor, "transcribe_audio", fake_transcription),
            mock.patch.object(transcript_processor, "log_transcript_step"),
            mock.patch.object(transcript_processor.transcript_versions, "sync_existing"),
            mock.patch.object(transcript_processor, "get_whisper_device_config", return_value=("cpu", "int8")),
            mock.patch.object(processor, "_heartbeat_whisper_job"),
            mock.patch.object(processor, "_write_whisper_phase"),
            mock.patch.object(processor, "_remove_whisper_phase"),
            mock.patch("content_history.save_lock", return_value=nullcontext()),
            mock.patch("content_history.capture", return_value={}),
            mock.patch("content_history.record"),
        ):
            processor._process_whisper_transcript_sync(
                "audit_fixture",
                "mock://no-audio",
                str(output_path),
                model="base",
                prompt=None,
            )
        parsed = json.loads(output_path.read_text(encoding="utf-8"))

    print("Final JSON emitted by TranscriptProcessor._process_whisper_transcript_sync:")
    print(json.dumps(parsed, ensure_ascii=False, indent=2))
    print(
        "Prompt passed to transcriber: "
        f"{captured.get('prompt')!r} (None => empty initial_prompt)"
    )
    raw_keys = sorted(raw_words[0])
    parsed_keys = sorted(parsed[0])
    print(f"Raw word keys: {raw_keys}")
    print(f"Parsed segment keys: {parsed_keys}")
    print(
        "Current structured SRT path preserves per-word start/end/probability, "
        "mean confidence, and language while retaining legacy top-level fields."
    )
    print("A plain SRT string alone cannot carry that metadata.")
    print("NOTE: the raw word records here are a deterministic mock fixture, not a live model call.")


def show_chunk_boundaries():
    heading("3. CLOUD CHUNK BOUNDARIES (MOCKED TRANSCRIPTION, REAL SPLITTER)")
    chunk_calls = []
    transcription_calls = []

    def fake_extract(video_path, output_path, start, duration):
        chunk_calls.append((start, duration))

    def fake_chunk(audio_path, api_model, api_key, prompt=None, on_step=None):
        index = len(transcription_calls)
        transcription_calls.append(audio_path)
        if index == 0:
            return [{
                "start": 1196.0, "end": 1200.0,
                "text": "We study neural networks",
            }]
        return [{
            "start": 0.2, "end": 2.2,
            "text": "neural networks in practice",
        }]

    with mock.patch.dict("os.environ", {"GROQ_API_KEY": "diagnostic-placeholder"}, clear=False), \
            mock.patch.object(cloud_transcribe, "media_duration", return_value=1500.0), \
            mock.patch.object(cloud_transcribe, "extract_audio_chunk", fake_extract), \
            mock.patch.object(cloud_transcribe, "_transcribe_groq_chunk", fake_chunk):
        outputs = list(cloud_transcribe.transcribe_audio_cloud(
            "mock://no-video",
            "groq:whisper-large-v3-turbo",
            prompt=None,
        ))

    print(f"Provider chunk size: {cloud_transcribe.CHUNK_SECONDS['groq']}s")
    print("Extracted intervals (start, duration):")
    for start, duration in chunk_calls:
        print(f"  [{start:.3f}s, {start + duration:.3f}s)  duration={duration:.3f}s")
    print(
        "Nominal chunk seam: 1200.000s; actual overlap window: "
        f"{cloud_transcribe.OVERLAP_SECONDS:.1f}s"
    )
    print("Mock words after absolute-offset mapping and boundary deduplication:")
    for index, (items, _) in enumerate(outputs, start=1):
        print(f"  chunk {index}: {json.dumps(items, ensure_ascii=False)}")
    combined = [item for items, _ in outputs for item in items]
    print("Combined absolute-time output:")
    print(json.dumps(combined, ensure_ascii=False, indent=2))
    print(
        "The phrases are mocked; overlap extraction, absolute-time offsets, "
        "and repeated-word removal use cloud_transcribe.transcribe_audio_cloud."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--references",
        type=Path,
        help="Optional evaluate_dataset reference JSON for a real WER run.",
    )
    args = parser.parse_args()
    show_accuracy(args.references)
    show_timing_loss()
    show_chunk_boundaries()
    print(f"\nAudit finished. Repository data was read only; mock files were temporary.")


if __name__ == "__main__":
    main()
