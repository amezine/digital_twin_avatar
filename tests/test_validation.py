"""Unit tests for automated voice sample and avatar photo quality validation."""

import math
import struct
import wave
import zlib
from pathlib import Path

import pytest

from digital_twin.validation import (
    normalize_audio_to_wav,
    validate_avatar_photo,
    validate_voice_sample,
)


def _write_wav(
    path: Path,
    *,
    seconds: float,
    sample_rate: int = 24000,
    amplitude: int = 10000,
) -> None:
    n_frames = int(seconds * sample_rate)
    samples = [
        int(amplitude * math.sin(2 * math.pi * 440.0 * i / sample_rate)) for i in range(n_frames)
    ]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n_frames}h", *samples))


def _write_png(path: Path, width: int, height: int) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\x40\x40\x40" * width for _ in range(height))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


def test_voice_validation_passes_clean_clip(tmp_path: Path) -> None:
    wav = tmp_path / "clean.wav"
    _write_wav(wav, seconds=12.0, sample_rate=24000, amplitude=12000)

    res = validate_voice_sample(wav)
    assert res.ok is True
    assert res.warnings == []
    assert res.metrics["duration_seconds"] == pytest.approx(12.0, abs=0.1)
    assert res.metrics["sample_rate_hz"] == 24000
    assert "no warnings" in res.format_markdown().lower()


def test_voice_validation_warns_short_low_sr_and_clipping(tmp_path: Path) -> None:
    wav = tmp_path / "bad.wav"
    _write_wav(wav, seconds=2.0, sample_rate=8000, amplitude=32767)

    res = validate_voice_sample(wav)
    assert res.ok is True
    joined = " ".join(res.warnings).lower()
    assert "2.0s" in joined
    assert "8000 hz" in joined
    assert "clipping" in joined


def test_voice_validation_warns_silent_clip(tmp_path: Path) -> None:
    wav = tmp_path / "silent.wav"
    _write_wav(wav, seconds=10.0, sample_rate=16000, amplitude=0)

    res = validate_voice_sample(wav)
    assert res.ok is True
    assert any("quiet" in w.lower() or "silent" in w.lower() for w in res.warnings)


def test_voice_validation_rejects_corrupt_file(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.wav"
    bad.write_bytes(b"not-a-wave-file")
    res = validate_voice_sample(bad)
    assert res.ok is False
    assert len(res.errors) == 1


def test_normalize_audio_copies_wav_and_requires_ffmpeg_for_mp3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "voice.wav"
    _write_wav(src, seconds=6.0, sample_rate=16000)
    dest = tmp_path / "out" / "reference.wav"

    out, converted = normalize_audio_to_wav(src, dest)
    assert out == dest.resolve()
    assert converted is False
    assert dest.is_file()

    mp3 = tmp_path / "voice.mp3"
    mp3.write_bytes(b"ID3fake")
    monkeypatch.setattr("digital_twin.validation.shutil.which", lambda _cmd: None)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        normalize_audio_to_wav(mp3, tmp_path / "out2" / "reference.wav")


def test_avatar_validation_warns_small_and_extreme_aspect(tmp_path: Path) -> None:
    small = tmp_path / "small.png"
    _write_png(small, width=256, height=640)

    res = validate_avatar_photo(small)
    assert res.ok is True
    joined = " ".join(res.warnings).lower()
    assert "256x640" in joined
    assert "aspect ratio" in joined


def test_avatar_validation_rejects_corrupt_bytes(tmp_path: Path) -> None:
    corrupt = tmp_path / "broken.png"
    corrupt.write_bytes(b"totally not a png")
    res = validate_avatar_photo(corrupt)
    assert res.ok is False
    assert len(res.errors) == 1
