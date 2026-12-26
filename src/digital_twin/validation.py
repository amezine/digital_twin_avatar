"""Input quality validation and WAV normalization for voice samples and avatar photos."""

from __future__ import annotations

import array
import math
import shutil
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MIN_RECOMMENDED_AUDIO_SECONDS = 5.0
MAX_RECOMMENDED_AUDIO_SECONDS = 30.0
MIN_RECOMMENDED_SAMPLE_RATE = 16000
CLIPPING_PEAK_THRESHOLD = 0.99
QUIET_RMS_THRESHOLD = 0.005
SILENCE_FRAME_THRESHOLD = 0.01
MAX_SILENCE_RATIO = 0.65

MIN_RECOMMENDED_IMAGE_DIM = 512
MAX_ASPECT_RATIO = 2.2
MIN_FACE_AREA_RATIO = 0.02


@dataclass(frozen=True)
class ValidationResult:
    """Preflight quality assessment for an uploaded voice clip or portrait photo."""

    ok: bool
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def format_markdown(self) -> str:
        lines: list[str] = []
        if self.errors:
            lines.append("**Validation errors:**")
            lines.extend(f"- {err}" for err in self.errors)
        if self.warnings:
            lines.append("**Quality recommendations:**")
            lines.extend(f"- {warn}" for warn in self.warnings)
        if not self.errors and not self.warnings:
            lines.append("Quality check passed with no warnings.")
        return "\n".join(lines)


def normalize_audio_to_wav(src_path: Path, dest_wav: Path) -> tuple[Path, bool]:
    """Convert uploaded audio (e.g., .mp3/.m4a/.ogg/.flac) to PCM 16-bit WAV via ffmpeg.

    Returns:
        (dest_path, converted_via_ffmpeg)
    """
    src = Path(src_path).expanduser().resolve()
    dest = Path(dest_wav).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    if src.suffix.lower() == ".wav":
        if src != dest:
            shutil.copy2(src, dest)
        return dest, False

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            f"ffmpeg is required to normalize '{src.suffix}' audio to WAV, "
            "but ffmpeg was not found."
        )

    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(src),
            "-vn",
            "-acodec",
            "pcm_s16le",
            str(dest),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return dest, True


def _read_wav_stats_stdlib(audio_path: Path) -> tuple[float, int, int, float, float, float]:
    """Compute (duration, sr, channels, peak, rms, silence_ratio) using stdlib wave."""
    with wave.open(str(audio_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sample_rate <= 0 or n_frames <= 0:
        return 0.0, sample_rate, channels, 0.0, 0.0, 1.0

    duration = n_frames / float(sample_rate)
    if sampwidth == 2:
        samples = array.array("h")
        samples.frombytes(raw)
        scale = 32768.0
    elif sampwidth == 1:
        samples = array.array("B")
        samples.frombytes(raw)
        floats = [(s - 128) / 128.0 for s in samples]
        return _summarize_float_samples(floats, duration, sample_rate, channels)
    else:
        return duration, sample_rate, channels, 0.0, 0.0, 0.0

    floats = [abs(s) / scale for s in samples]
    if not floats:
        return duration, sample_rate, channels, 0.0, 0.0, 1.0
    peak = max(floats)
    rms = math.sqrt(sum(v * v for v in floats) / len(floats))
    silent_count = sum(1 for v in floats if v < SILENCE_FRAME_THRESHOLD)
    silence_ratio = silent_count / len(floats)
    return duration, sample_rate, channels, peak, rms, silence_ratio


def _summarize_float_samples(
    samples: list[float],
    duration: float,
    sample_rate: int,
    channels: int,
) -> tuple[float, int, int, float, float, float]:
    if not samples:
        return duration, sample_rate, channels, 0.0, 0.0, 1.0
    abs_vals = [abs(v) for v in samples]
    peak = max(abs_vals)
    rms = math.sqrt(sum(v * v for v in abs_vals) / len(abs_vals))
    silence_ratio = sum(1 for v in abs_vals if v < SILENCE_FRAME_THRESHOLD) / len(abs_vals)
    return duration, sample_rate, channels, peak, rms, silence_ratio


def _read_audio_stats(audio_path: Path) -> tuple[float, int, int, float, float, float]:
    try:
        import numpy as np
        import soundfile as sf

        data, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
        n_frames, channels = data.shape
        if sample_rate <= 0 or n_frames <= 0:
            return 0.0, int(sample_rate), int(channels), 0.0, 0.0, 1.0
        duration = n_frames / float(sample_rate)
        mono = np.mean(np.abs(data), axis=1)
        peak = float(np.max(np.abs(data)))
        rms = float(np.sqrt(np.mean(data * data)))
        silence_ratio = float(np.mean(mono < SILENCE_FRAME_THRESHOLD))
        return duration, int(sample_rate), int(channels), peak, rms, silence_ratio
    except ImportError:
        return _read_wav_stats_stdlib(audio_path)


def validate_voice_sample(audio_path: Path | str) -> ValidationResult:
    """Validate a reference voice clip for duration, sample rate, clipping, and silence."""
    path = Path(audio_path)
    if not path.is_file():
        return ValidationResult(ok=False, errors=[f"Voice sample not found: {path}"])

    try:
        duration, sample_rate, channels, peak, rms, silence_ratio = _read_audio_stats(path)
    except Exception as exc:
        return ValidationResult(
            ok=False, errors=[f"Could not read audio file '{path.name}': {exc}"]
        )

    metrics = {
        "duration_seconds": round(duration, 2),
        "sample_rate_hz": sample_rate,
        "channels": channels,
        "peak_amplitude": round(peak, 4),
        "rms_level": round(rms, 4),
        "silence_ratio": round(silence_ratio, 3),
    }

    if duration <= 0.0 or sample_rate <= 0:
        return ValidationResult(
            ok=False,
            errors=["Audio clip contains no playable frames."],
            metrics=metrics,
        )

    warnings: list[str] = []
    if duration < MIN_RECOMMENDED_AUDIO_SECONDS:
        warnings.append(
            f"Voice clip is {duration:.1f}s; 10–20 seconds of clean speech is recommended "
            "for reliable voice cloning."
        )
    elif duration > MAX_RECOMMENDED_AUDIO_SECONDS:
        warnings.append(
            f"Voice clip is {duration:.1f}s; trimming to 10–25 seconds reduces memory use "
            "and improves speaker consistency."
        )

    if sample_rate < MIN_RECOMMENDED_SAMPLE_RATE:
        warnings.append(
            f"Sample rate is {sample_rate} Hz; at least 16,000 Hz (ideally 24–48 kHz) "
            "is recommended."
        )

    if peak >= CLIPPING_PEAK_THRESHOLD:
        warnings.append(
            f"Audio shows clipping (peak={peak:.2f}); lowering microphone gain will "
            "produce cleaner voice cloning."
        )

    if rms < QUIET_RMS_THRESHOLD:
        warnings.append(
            "Audio is very quiet or nearly silent; check microphone gain before saving."
        )
    elif silence_ratio > MAX_SILENCE_RATIO:
        warnings.append(
            f"About {int(silence_ratio * 100)}% of the clip is silence; trimming long pauses "
            "improves voice cloning fidelity."
        )

    return ValidationResult(ok=True, warnings=warnings, metrics=metrics)


def _inspect_image_dimensions_and_faces(
    image_path: Path,
) -> tuple[int, int, int | None, float | None]:
    """Return (width, height, face_count_or_none, primary_face_area_ratio_or_none)."""
    try:
        import cv2

        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError("OpenCV could not decode image bytes.")
        height, width = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if not cascade_path.is_file():
            return int(width), int(height), None, None
        cascade = cv2.CascadeClassifier(str(cascade_path))
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
        face_count = len(faces)
        face_ratio = 0.0
        if face_count > 0:
            max_area = max(int(w) * int(h) for (_x, _y, w, h) in faces)
            face_ratio = max_area / float(width * height)
        return int(width), int(height), face_count, face_ratio
    except ImportError:
        pass

    try:
        from PIL import Image

        with Image.open(image_path) as im:
            im.verify()
        with Image.open(image_path) as im:
            width, height = im.size
        return int(width), int(height), None, None
    except ImportError:
        pass

    # Minimal PNG/JPEG fallback when neither OpenCV nor Pillow is installed
    header = image_path.read_bytes()[:32]
    if header.startswith(b"\x89PNG\r\n\x1a\n") and len(header) >= 24:
        width = int.from_bytes(header[16:20], "big")
        height = int.from_bytes(header[20:24], "big")
        return width, height, None, None
    if header.startswith(b"\xff\xd8\xff"):
        return 0, 0, None, None
    raise ValueError("File is not a recognized valid image.")


def validate_avatar_photo(image_path: Path | str) -> ValidationResult:
    """Validate an uploaded avatar reference photo for readability, size, framing, and face box."""
    path = Path(image_path)
    if not path.is_file():
        return ValidationResult(ok=False, errors=[f"Avatar photo not found: {path}"])

    try:
        width, height, face_count, face_ratio = _inspect_image_dimensions_and_faces(path)
    except Exception as exc:
        return ValidationResult(ok=False, errors=[f"Could not read image '{path.name}': {exc}"])

    metrics: dict[str, Any] = {
        "width": width,
        "height": height,
        "faces_detected": face_count,
        "face_area_ratio": round(face_ratio, 4) if face_ratio is not None else None,
    }

    warnings: list[str] = []
    if width > 0 and height > 0:
        short_edge = min(width, height)
        if short_edge < MIN_RECOMMENDED_IMAGE_DIM:
            warnings.append(
                f"Image resolution is {width}x{height}; at least {MIN_RECOMMENDED_IMAGE_DIM}px "
                "on the shorter side is recommended."
            )
        aspect = max(width / height, height / width)
        if aspect > MAX_ASPECT_RATIO:
            warnings.append(
                f"Unusual aspect ratio ({width}x{height}); standard portrait or half-body "
                "framing works best."
            )

    if face_count is not None:
        if face_count == 0:
            warnings.append(
                "No frontal face was detected automatically. Use a well-lit, front-facing "
                "half-body portrait for best lip-sync and gestures."
            )
        elif face_count > 1:
            warnings.append(
                f"Detected {face_count} faces; crop the photo to a single speaker "
                "for reliable EchoMimicV3 tracking."
            )
        elif face_ratio is not None and face_ratio < MIN_FACE_AREA_RATIO:
            warnings.append(
                "Face occupies a very small portion of the frame; closer half-body framing "
                "improves facial clarity and lip-sync."
            )

    return ValidationResult(ok=True, warnings=warnings, metrics=metrics)
