import ctypes
import logging
import math
import sys
import time

import torch
from faster_whisper import WhisperModel, BatchedInferencePipeline
from audio_decoder import decode_audio_samples

INITIAL_PROMPT_CHARACTERS = 800


def get_whisper_device_config(on_step=None):
    """Use CUDA only when Whisper's native runtime libraries can load."""
    if torch.cuda.is_available():
        libraries = (
            ("cublasLt64_12.dll", "cublas64_12.dll", "cudnn64_9.dll")
            if sys.platform == "win32"
            else ("libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9")
        )
        try:
            for library in libraries:
                ctypes.CDLL(library)
        except OSError as error:
            message = (
                f"Whisper GPU libraries could not load ({error}); using CPU int8 instead. "
                "Choose Groq for faster transcription, or install CUDA 12 cuBLAS and cuDNN 9 "
                "and restart the server with their library directories on the loader path."
            )
            logging.getLogger(__name__).warning(message)
            if on_step:
                on_step(message)
            return "cpu", "int8"
        return "cuda", "float16"
    return "cpu", "int8"


def convert_to_srt_time(time_in_seconds):
    hours, remainder = divmod(time_in_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    milliseconds = (seconds - int(seconds)) * 1000
    return f"{int(hours):02}:{int(minutes):02}:{int(seconds):02},{int(milliseconds):03}"


class TranscriptionSRT(str):
    """SRT-compatible string carrying structured metadata for new consumers."""

    def __new__(cls, value, segments):
        instance = super().__new__(cls, value)
        instance.segments = segments
        return instance


def word_timestamps_to_segments(word_timestamps, language=None):
    sentences = []
    sentence_words = []

    def append_sentence():
        if not sentence_words:
            return
        start = sentence_words[0]["start"]
        end = sentence_words[-1]["end"]
        sentence = {
            "text": "".join(word["word"] for word in sentence_words).strip(),
            "start": start,
            "end": end,
            "duration": end - start,
            "words": [dict(word) for word in sentence_words],
        }
        probabilities = [
            word["probability"] for word in sentence_words
            if isinstance(word.get("probability"), (int, float))
            and not isinstance(word.get("probability"), bool)
            and math.isfinite(float(word["probability"]))
            and 0 <= float(word["probability"]) <= 1
        ]
        if probabilities:
            sentence["confidence"] = sum(probabilities) / len(probabilities)
        if language:
            sentence["language"] = language
        sentences.append(sentence)
        sentence_words.clear()

    for index, word_info in enumerate(word_timestamps):
        word = {
            "word": word_info["word"],
            "start": float(word_info["start"]),
            "end": float(word_info["end"]),
        }
        probability = word_info.get("probability")
        if (
            isinstance(probability, (int, float)) and not isinstance(probability, bool)
            and math.isfinite(float(probability)) and 0 <= float(probability) <= 1
        ):
            word["probability"] = float(probability)
        sentence_words.append(word)
        word = word_info["word"]
        if any(mark in word for mark in (".", "?", "!")) or index == len(word_timestamps) - 1:
            append_sentence()
    return sentences


def timestamps_to_srt(word_timestamps):
    sentences = word_timestamps_to_segments(word_timestamps)

    srt_format_corrected = ""
    for index, sent in enumerate(sentences):
        start_srt = convert_to_srt_time(sent["start"])
        end_srt = convert_to_srt_time(sent["end"])
        srt_format_corrected += f"{index + 1}\n{start_srt} --> {end_srt}\n{sent['text']}\n\n"

    return srt_format_corrected


WHISPER_MODELS = ("turbo", "large-v3", "medium", "small", "base")


def describe_transcription_method(device):
    return "batched (batch size 16)" if device == "cuda" else "streaming with VAD"


def format_clock(seconds):
    seconds = max(0, int(seconds or 0))
    return f"{seconds // 60}:{seconds % 60:02d}"


def transcribe_audio(
    file_path, batch_size=16, model_name="turbo", prompt=None, on_step=None, language=None
):
    """Transcribe audio file and yield sentences as they are processed."""
    if model_name not in WHISPER_MODELS:
        raise ValueError(f"Unsupported Whisper model: {model_name}")
    step = on_step or (lambda message: None)
    device, compute_type = get_whisper_device_config(on_step=step)
    print(f"Whisper model: {model_name}")
    print(f"Whisper device: {device}")
    print(f"Whisper compute type: {compute_type}")
    step(
        f"Loading Whisper {model_name} on the {device.upper()} ({compute_type}); "
        "the first use in a session downloads the model"
    )
    started = time.monotonic()
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    step(f"Whisper model loaded in {time.monotonic() - started:.0f}s")
    prompt = str(prompt or "").strip()[:INITIAL_PROMPT_CHARACTERS] or None
    prompt_options = {"initial_prompt": prompt} if prompt else {}
    step("Decoding the audio with FFmpeg (without PyAV)")
    started = time.monotonic()
    audio = decode_audio_samples(file_path)
    step(f"Audio decoded in {time.monotonic() - started:.0f}s; detecting the spoken language")
    if device == "cuda":
        inference_model = BatchedInferencePipeline(model=model)
        language_options = {"language": language} if language else {}
        segments, info = inference_model.transcribe(
            audio,
            batch_size=batch_size,
            word_timestamps=True,
            log_progress=True,
            **language_options,
            **prompt_options,
        )
    else:
        language_options = {"language": language} if language else {}
        segments, info = model.transcribe(
            audio,
            word_timestamps=True,
            log_progress=True,
            vad_filter=True,
            **language_options,
            **prompt_options,
        )
    total_duration = info.duration
    print(total_duration)
    language = getattr(info, "language", None)
    language_text = f", detected language {language}" if language else ""
    step(
        f"Audio ready in {time.monotonic() - started:.0f}s: "
        f"{format_clock(total_duration)} of audio{language_text}"
    )
    step(
        "Transcribing on the GPU" if device == "cuda"
        else "Transcribing on the CPU (much slower than on a GPU; an online model is faster)"
    )

    processed_duration = 0
    next_milestone = 20
    for segment in segments:
        word_list = []
        for word in getattr(segment, "words", None) or []:
            word_list.append({
                "start": float(word.start),
                "end": float(word.end),
                "word": word.word,
                **(
                    {"probability": float(word.probability)}
                    if isinstance(getattr(word, "probability", None), (int, float))
                    and not isinstance(getattr(word, "probability", None), bool)
                    and math.isfinite(float(word.probability))
                    and 0 <= float(word.probability) <= 1 else {}
                ),
            })

        if word_list:
            processed_duration = max(processed_duration, word_list[-1]["end"])

        progress = min(100, (processed_duration / total_duration) * 100) if total_duration > 0 else 0
        if progress >= next_milestone:
            step(
                f"Transcribed {int(progress)}% "
                f"({format_clock(processed_duration)} of {format_clock(total_duration)})"
            )
            next_milestone = (int(progress) // 20 + 1) * 20
        structured_segments = word_timestamps_to_segments(word_list, language)
        sentence_data = TranscriptionSRT(timestamps_to_srt(word_list), structured_segments)
        yield sentence_data, progress
