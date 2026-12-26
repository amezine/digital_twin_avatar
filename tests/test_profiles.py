"""Unit tests for local voice and avatar profile storage."""

import math
import struct
import wave
from pathlib import Path

import pytest

from digital_twin.config import WorkspacePaths
from digital_twin.profiles import ProfileStore, slugify


def _write_tone_wav(path: Path, seconds: float = 10.0, sample_rate: int = 24000) -> None:
    n_frames = int(seconds * sample_rate)
    samples = [
        int(10000 * math.sin(2 * math.pi * 440.0 * i / sample_rate)) for i in range(n_frames)
    ]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n_frames}h", *samples))


def _write_minimal_png(path: Path, width: int = 768, height: int = 768) -> None:
    # Minimal valid PNG header + IHDR chunk (enough for header/Pillow inspection)
    import zlib

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_row = b"\x00" + b"\x80\x80\x80" * width
    idat = zlib.compress(raw_row * height)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


def test_slugify_normalizes_and_rejects_empty() -> None:
    assert slugify("My Studio Voice!") == "my-studio-voice"
    assert slugify("  Half_Body 2026  ") == "half-body-2026"
    with pytest.raises(ValueError):
        slugify("   !!!   ")


def test_voice_profile_crud(tmp_path: Path) -> None:
    store = ProfileStore(WorkspacePaths(tmp_path))
    sample_wav = tmp_path / "sample.wav"
    _write_tone_wav(sample_wav, seconds=10.0, sample_rate=24000)

    saved, validation = store.save_voice_profile_with_validation(
        name="Studio Mic",
        audio_source=sample_wav,
        transcript="Hello from my studio microphone.",
        notes="Clean room recording",
    )
    assert saved.slug == "studio-mic"
    assert saved.audio_path.is_file()
    assert saved.transcript == "Hello from my studio microphone."
    assert validation.ok is True
    assert validation.warnings == []

    loaded = store.get_voice_profile("Studio Mic")
    assert loaded == saved
    assert len(store.list_voice_profiles()) == 1

    assert store.delete_voice_profile("studio-mic") is True
    assert store.delete_voice_profile("studio-mic") is False
    assert store.list_voice_profiles() == []


def test_avatar_profile_crud_and_extension_validation(tmp_path: Path) -> None:
    store = ProfileStore(WorkspacePaths(tmp_path))
    photo = tmp_path / "me.png"
    _write_minimal_png(photo, width=768, height=768)

    saved, validation = store.save_avatar_profile_with_validation(
        name="Office Half Body", image_source=photo
    )
    assert saved.slug == "office-half-body"
    assert saved.image_path.is_file()
    assert validation.ok is True
    assert validation.metrics["width"] == 768
    assert len(store.list_avatar_profiles()) == 1

    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError):
        store.save_avatar_profile(name="Bad", image_source=bad_file)

    assert store.delete_avatar_profile("office-half-body") is True
    assert store.list_avatar_profiles() == []
