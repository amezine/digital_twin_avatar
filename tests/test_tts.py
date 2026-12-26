"""Unit tests for VoxCPM2 request mapping and cloning strategies."""

from pathlib import Path

import pytest

from digital_twin.tts import TTSRequest, build_voxcpm2_kwargs, resolve_cloning_mode


def test_auto_uses_controllable_when_style_prompt_set(tmp_path: Path) -> None:
    wav = tmp_path / "ref.wav"
    wav.write_bytes(b"RIFF")
    req = TTSRequest(
        text="Welcome to the demo.",
        reference_audio=wav,
        reference_transcript="Original clip text.",
        style_prompt="warm and energetic presenter",
        cloning_mode="auto",
    )
    assert resolve_cloning_mode(req) == "controllable"
    kwargs = build_voxcpm2_kwargs(req)
    assert kwargs["text"] == "(warm and energetic presenter)Welcome to the demo."
    assert kwargs["reference_wav_path"] == str(wav)
    assert "prompt_wav_path" not in kwargs


def test_auto_uses_ultimate_when_transcript_set_without_style(tmp_path: Path) -> None:
    wav = tmp_path / "ref.wav"
    wav.write_bytes(b"RIFF")
    req = TTSRequest(
        text="Welcome\n  to   the demo.",
        reference_audio=wav,
        reference_transcript="Exact reference words.",
        cloning_mode="auto",
    )
    assert resolve_cloning_mode(req) == "ultimate"
    kwargs = build_voxcpm2_kwargs(req)
    assert kwargs["text"] == "Welcome to the demo."
    assert kwargs["prompt_wav_path"] == str(wav)
    assert kwargs["prompt_text"] == "Exact reference words."
    assert kwargs["reference_wav_path"] == str(wav)


def test_ultimate_requires_transcript(tmp_path: Path) -> None:
    wav = tmp_path / "ref.wav"
    wav.write_bytes(b"RIFF")
    req = TTSRequest(
        text="Hello.",
        reference_audio=wav,
        reference_transcript="",
        cloning_mode="ultimate",
    )
    with pytest.raises(ValueError, match="transcript"):
        build_voxcpm2_kwargs(req)


def test_empty_script_rejected(tmp_path: Path) -> None:
    wav = tmp_path / "ref.wav"
    wav.write_bytes(b"RIFF")
    req = TTSRequest(text="   ", reference_audio=wav)
    with pytest.raises(ValueError, match="empty"):
        build_voxcpm2_kwargs(req)
