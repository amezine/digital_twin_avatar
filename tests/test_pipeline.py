"""Unit tests for DigitalTwinPipeline orchestration, streaming callbacks, and CLI parsing."""

import json
import math
import struct
import wave
import zlib
from pathlib import Path

from digital_twin.avatar import AvatarRenderRequest, LogCallback, ProgressCallback
from digital_twin.config import WorkspacePaths
from digital_twin.pipeline import DigitalTwinPipeline, build_cli_parser
from digital_twin.tts import TTSRequest


def _write_tone_wav(path: Path, seconds: float = 2.0, sample_rate: int = 24000) -> None:
    n_frames = int(seconds * sample_rate)
    samples = [int(8000 * math.sin(2 * math.pi * 440.0 * i / sample_rate)) for i in range(n_frames)]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n_frames}h", *samples))


def _write_png(path: Path, width: int = 512, height: int = 512) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\x40\x40\x40" * width for _ in range(height))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


class FakeTTSEngine:
    def synthesize(
        self,
        request: TTSRequest,
        output_wav_path: Path | str,
        *,
        unload_after: bool = True,
    ) -> tuple[Path, int, str]:
        out = Path(output_wav_path)
        _write_tone_wav(out, seconds=2.0, sample_rate=48000)
        return out, 48000, "ultimate"


class FakeAvatarRunner:
    def render(
        self,
        request: AvatarRenderRequest,
        *,
        progress_callback: ProgressCallback | None = None,
        log_callback: LogCallback | None = None,
    ) -> Path:
        if log_callback:
            log_callback("[avatar] fake chunk 1/1")
        if progress_callback:
            progress_callback(0.5, "fake step 4/8")
            progress_callback(1.0, "fake done")
        request.output_video_path.write_bytes(b"fake-mp4-bytes")
        return request.output_video_path


def test_full_pipeline_creates_structured_outputs_and_streams_progress(tmp_path: Path) -> None:
    paths = WorkspacePaths(tmp_path)
    pipeline = DigitalTwinPipeline(
        paths,
        tts_engine=FakeTTSEngine(),  # type: ignore[arg-type]
        avatar_runner=FakeAvatarRunner(),  # type: ignore[arg-type]
    )

    ref_wav = tmp_path / "my_voice.wav"
    _write_tone_wav(ref_wav, seconds=10.0)
    ref_img = tmp_path / "my_face.png"
    _write_png(ref_img, width=512, height=512)

    pipeline.profiles.save_voice_profile("Me", ref_wav, transcript="Hello world.")
    pipeline.profiles.save_avatar_profile("Office", ref_img)

    progress_events: list[tuple[float, str]] = []
    log_lines: list[str] = []

    run_dir, audio_path, video_path, meta = pipeline.generate_full_video(
        text="Welcome to my channel!",
        voice_profile="Me",
        avatar_profile="Office",
        avatar_mode="flash",
        run_label="intro",
        progress_callback=lambda f, m: progress_events.append((f, m)),
        log_callback=log_lines.append,
    )

    assert run_dir.is_dir()
    assert (run_dir / "script.txt").read_text(encoding="utf-8").strip() == "Welcome to my channel!"
    assert audio_path.is_file()
    assert video_path.is_file()
    assert meta.audio_duration_seconds == 2.0
    assert meta.avatar_mode == "flash"

    assert any("Stage 1/2" in msg for _f, msg in progress_events)
    assert any("Stage 2/2" in msg for _f, msg in progress_events)
    assert progress_events[-1][0] == 1.0
    assert any("[tts]" in line for line in log_lines)
    assert any("[avatar]" in line for line in log_lines)

    saved_meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert saved_meta["voice_profile"] == "me"
    assert saved_meta["avatar_profile"] == "office"

    history = pipeline.list_history()
    assert len(history) == 1
    assert history[0]["run_id"] == meta.run_id


def test_cli_parser_defaults() -> None:
    parser = build_cli_parser()
    args = parser.parse_args(
        ["--voice", "me", "--avatar", "office", "--text", "Hello world", "--mode", "preview"]
    )
    assert args.voice == "me"
    assert args.avatar == "office"
    assert args.mode == "preview"
    assert args.resolution == 512
    assert args.audio_only is False
