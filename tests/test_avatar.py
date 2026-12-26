"""Unit tests for EchoMimicV3 frame alignment, chunking, progress parsing, and streaming."""

import sys
from pathlib import Path

import pytest

from digital_twin.avatar import (
    AvatarRenderRequest,
    align_video_length,
    build_flash_command,
    build_preview_command,
    parse_step_progress,
    parse_window_progress,
    plan_audio_chunks,
    run_streaming_subprocess,
)
from digital_twin.config import WorkspacePaths


def test_align_video_length_matches_vae_ratio() -> None:
    assert align_video_length(1.0, fps=25, temporal_compression=4) == 25
    assert align_video_length(3.24, fps=25, temporal_compression=4) == 81
    assert align_video_length(0.05, fps=25, temporal_compression=4) == 5


def test_plan_audio_chunks_single_and_multi() -> None:
    assert plan_audio_chunks(4.0, max_chunk_seconds=5.0) == [(0.0, 4.0)]

    chunks = plan_audio_chunks(20.0, max_chunk_seconds=5.0)
    assert len(chunks) == 4
    assert chunks[0] == (0.0, 5.0)
    assert chunks[-1] == (15.0, 20.0)

    chunks_23 = plan_audio_chunks(23.0, max_chunk_seconds=5.0)
    assert len(chunks_23) == 5
    assert chunks_23[0][0] == 0.0
    assert chunks_23[-1][1] == pytest.approx(23.0)


def test_progress_line_parsers() -> None:
    assert parse_step_progress(" 50%|█████     | 4/8 [00:12<00:12,  3.00s/it]") == (4, 8)
    assert parse_step_progress("Denoising step 12/20 completed") == (12, 20)
    assert parse_step_progress("Loading weights...") is None

    assert parse_window_progress("[preview] Window 2/5 (frames 73..154/300)") == (2, 5)
    assert parse_window_progress("unrelated log line") is None


def test_run_streaming_subprocess_streams_cr_and_lf_lines(tmp_path: Path) -> None:
    script = (
        "import sys; "
        "sys.stdout.write('init\\n'); "
        "sys.stderr.write(' 50%|#####| 4/8\\r100%|##########| 8/8\\n'); "
        "sys.stdout.flush(); sys.stderr.flush()"
    )
    logs: list[str] = []
    steps: list[tuple[int, int]] = []

    def on_line(line: str) -> None:
        parsed = parse_step_progress(line)
        if parsed is not None:
            steps.append(parsed)

    run_streaming_subprocess(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        log_callback=logs.append,
        line_callback=on_line,
    )
    assert "init" in logs
    assert steps == [(4, 8), (8, 8)]


def test_run_streaming_subprocess_raises_on_nonzero_exit(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="exited with code 2"):
        run_streaming_subprocess(
            [sys.executable, "-c", "import sys; print('boom'); sys.exit(2)"],
            cwd=tmp_path,
        )


def test_build_flash_and_preview_commands(tmp_path: Path) -> None:
    paths = WorkspacePaths(tmp_path)
    req = AvatarRenderRequest(
        image_path=tmp_path / "portrait.png",
        audio_path=tmp_path / "audio.wav",
        output_video_path=tmp_path / "out.mp4",
        mode="flash",
        resolution=512,
        seed=99,
    )

    flash_cmd = build_flash_command(
        paths,
        image_path=req.image_path,
        audio_path=req.audio_path,
        save_dir=tmp_path / "save",
        video_length=81,
        request=req,
        python_executable="python3",
    )
    assert flash_cmd[0] == "python3"
    assert flash_cmd[1].endswith("infer_flash.py")
    assert "--video_length" in flash_cmd
    assert flash_cmd[flash_cmd.index("--video_length") + 1] == "81"
    assert "--num_inference_steps" in flash_cmd
    assert flash_cmd[flash_cmd.index("--num_inference_steps") + 1] == "8"

    preview_req = AvatarRenderRequest(
        image_path=req.image_path,
        audio_path=req.audio_path,
        output_video_path=req.output_video_path,
        mode="preview",
        resolution=768,
    )
    preview_cmd = build_preview_command(paths, request=preview_req, python_executable="python3")
    assert preview_cmd[1].endswith("run_echomimic_preview.py")
    assert "--num-inference-steps" in preview_cmd
    assert preview_cmd[preview_cmd.index("--num-inference-steps") + 1] == "20"
    assert "--sample-size" in preview_cmd
    assert preview_cmd[preview_cmd.index("--sample-size") + 1] == "768"
