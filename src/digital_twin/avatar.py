"""Local talking-body avatar synthesis powered by EchoMimicV3 (Flash & Preview modes)."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from digital_twin.config import (
    DEFAULT_AVATAR_PROMPT,
    DEFAULT_NEGATIVE_PROMPT,
    AvatarMode,
    WorkspacePaths,
)

ProgressCallback = Callable[[float, str], None]
LogCallback = Callable[[str], None]

_TQDM_STEP_RE = re.compile(r"(?:\|\s*|step\s+)(\d+)\s*/\s*(\d+)", re.IGNORECASE)
_PREVIEW_WINDOW_RE = re.compile(r"\[preview\]\s+Window\s+(\d+)\s*/\s*(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class AvatarRenderRequest:
    """Parameters for EchoMimicV3 talking-body rendering."""

    image_path: Path
    audio_path: Path
    output_video_path: Path
    mode: AvatarMode = "flash"
    prompt: str = DEFAULT_AVATAR_PROMPT
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    resolution: int = 512
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    audio_guidance_scale: float | None = None
    seed: int = 43
    fps: int = 25
    gpu_memory_mode: str = "sequential_cpu_offload"
    chunk_seconds: float = 5.0
    partial_video_length: int = 81
    overlap_video_length: int = 8


def parse_step_progress(line: str) -> tuple[int, int] | None:
    """Parse tqdm or step progress like '50%|████| 4/8' or 'step 3/20' -> (current, total)."""
    match = _TQDM_STEP_RE.search(line)
    if not match:
        return None
    current, total = int(match.group(1)), int(match.group(2))
    if total <= 0 or current > total:
        return None
    return current, total


def parse_window_progress(line: str) -> tuple[int, int] | None:
    """Parse '[preview] Window 2/5' progress lines -> (window_index, total_windows)."""
    match = _PREVIEW_WINDOW_RE.search(line)
    if not match:
        return None
    current, total = int(match.group(1)), int(match.group(2))
    if total <= 0 or current > total:
        return None
    return current, total


def run_streaming_subprocess(
    cmd: list[str],
    *,
    cwd: Path,
    log_callback: LogCallback | None = None,
    line_callback: Callable[[str], None] | None = None,
) -> None:
    """Execute a subprocess and stream combined stdout/stderr lines (including tqdm \\r updates)."""
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    tail_lines: list[str] = []

    buffer = ""
    while True:
        ch = proc.stdout.read(1)
        if ch == "" and proc.poll() is not None:
            break
        if ch in ("\n", "\r"):
            line = buffer.strip()
            buffer = ""
            if line:
                tail_lines.append(line)
                if len(tail_lines) > 40:
                    tail_lines.pop(0)
                if log_callback is not None:
                    log_callback(line)
                if line_callback is not None:
                    line_callback(line)
        else:
            buffer += ch

    if buffer.strip():
        line = buffer.strip()
        tail_lines.append(line)
        if log_callback is not None:
            log_callback(line)
        if line_callback is not None:
            line_callback(line)

    rc = proc.wait()
    if rc != 0:
        snippet = "\n".join(tail_lines[-10:])
        raise RuntimeError(
            f"Command exited with code {rc}: {' '.join(cmd[:3])}\nRecent output:\n{snippet}"
        )


def get_wav_duration_seconds(audio_path: Path) -> float:
    """Return audio duration in seconds using soundfile if installed, else stdlib wave."""
    try:
        import soundfile as sf

        info = sf.info(str(audio_path))
        return float(info.duration)
    except Exception:
        with wave.open(str(audio_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / float(rate) if rate > 0 else 0.0


def align_video_length(
    duration_seconds: float,
    fps: int = 25,
    temporal_compression: int = 4,
) -> int:
    """Align frame count to (temporal_compression * k + 1) as required by Wan2.1 VAE."""
    raw_frames = max(int(math.ceil(duration_seconds * fps)), temporal_compression + 1)
    aligned = ((raw_frames - 1) // temporal_compression) * temporal_compression + 1
    return max(aligned, temporal_compression + 1)


def plan_audio_chunks(
    total_duration: float,
    max_chunk_seconds: float = 5.0,
) -> list[tuple[float, float]]:
    """Split audio duration into balanced chunks to keep Flash VRAM bounded on long clips."""
    if total_duration <= 0:
        raise ValueError("Audio duration must be positive.")
    if max_chunk_seconds <= 0:
        raise ValueError("max_chunk_seconds must be positive.")
    if total_duration <= max_chunk_seconds:
        return [(0.0, total_duration)]

    num_chunks = math.ceil(total_duration / max_chunk_seconds)
    chunk_len = total_duration / num_chunks
    chunks: list[tuple[float, float]] = []
    for idx in range(num_chunks):
        start = idx * chunk_len
        end = total_duration if idx == num_chunks - 1 else (idx + 1) * chunk_len
        chunks.append((start, end))
    return chunks


def build_flash_command(
    paths: WorkspacePaths,
    *,
    image_path: Path,
    audio_path: Path,
    save_dir: Path,
    video_length: int,
    request: AvatarRenderRequest,
    python_executable: str | None = None,
) -> list[str]:
    """Build the CLI command for upstream antgroup/echomimic_v3/infer_flash.py."""
    py = python_executable or sys.executable
    steps = request.num_inference_steps if request.num_inference_steps is not None else 8
    guidance = request.guidance_scale if request.guidance_scale is not None else 6.0
    audio_guidance = (
        request.audio_guidance_scale if request.audio_guidance_scale is not None else 3.0
    )

    return [
        py,
        str(paths.echomimic_dir / "infer_flash.py"),
        "--image_path",
        str(image_path),
        "--audio_path",
        str(audio_path),
        "--prompt",
        request.prompt,
        "--negative_prompt",
        request.negative_prompt,
        "--num_inference_steps",
        str(steps),
        "--config_path",
        str(paths.echomimic_dir / "config" / "config.yaml"),
        "--model_name",
        str(paths.wan_base_dir),
        "--transformer_path",
        str(paths.echomimic_flash_transformer),
        "--wav2vec_model_dir",
        str(paths.flash_wav2vec_dir),
        "--save_path",
        str(save_dir),
        "--sampler_name",
        "Flow_Unipc",
        "--video_length",
        str(video_length),
        "--guidance_scale",
        str(guidance),
        "--audio_guidance_scale",
        str(audio_guidance),
        "--audio_scale",
        "1.0",
        "--neg_scale",
        "1.0",
        "--neg_steps",
        "0",
        "--seed",
        str(request.seed),
        "--enable_teacache",
        "--teacache_threshold",
        "0.05",
        "--num_skip_start_steps",
        "1",
        "--GPU_memory_mode",
        request.gpu_memory_mode,
        "--ulysses_degree",
        "1",
        "--ring_degree",
        "1",
        "--weight_dtype",
        "bfloat16",
        "--sample_size",
        str(request.resolution),
        str(request.resolution),
        "--fps",
        str(request.fps),
        "--shift",
        "5.0",
    ]


def build_preview_command(
    paths: WorkspacePaths,
    *,
    request: AvatarRenderRequest,
    python_executable: str | None = None,
) -> list[str]:
    """Build the CLI command for scripts/run_echomimic_preview.py."""
    py = python_executable or sys.executable
    steps = request.num_inference_steps if request.num_inference_steps is not None else 20
    guidance = request.guidance_scale if request.guidance_scale is not None else 4.0
    audio_guidance = (
        request.audio_guidance_scale if request.audio_guidance_scale is not None else 2.5
    )

    return [
        py,
        str(paths.scripts_dir / "run_echomimic_preview.py"),
        "--echomimic-dir",
        str(paths.echomimic_dir),
        "--model-dir",
        str(paths.wan_base_dir),
        "--transformer-path",
        str(paths.echomimic_preview_transformer),
        "--wav2vec-dir",
        str(paths.preview_wav2vec_dir),
        "--image-path",
        str(request.image_path),
        "--audio-path",
        str(request.audio_path),
        "--output-path",
        str(request.output_video_path),
        "--prompt",
        request.prompt,
        "--negative-prompt",
        request.negative_prompt,
        "--sample-size",
        str(request.resolution),
        "--num-inference-steps",
        str(steps),
        "--guidance-scale",
        str(guidance),
        "--audio-guidance-scale",
        str(audio_guidance),
        "--partial-video-length",
        str(request.partial_video_length),
        "--overlap-video-length",
        str(request.overlap_video_length),
        "--fps",
        str(request.fps),
        "--seed",
        str(request.seed),
    ]


class EchoMimicV3Runner:
    """Runs EchoMimicV3 in an isolated subprocess with live progress and log streaming."""

    def __init__(self, paths: WorkspacePaths) -> None:
        self.paths = paths

    def validate_installation(self, mode: AvatarMode) -> None:
        report = self.paths.readiness_report()
        missing: list[str] = []
        if not report["echomimic_repo"]:
            missing.append("third_party/echomimic_v3")
        if not report["wan_base"]:
            missing.append("models/Wan2.1-Fun-V1.1-1.3B-InP")
        if mode == "flash" and not report["echomimic_flash"]:
            missing.append("EchoMimicV3-Flash weights & chinese-wav2vec2-base")
        if mode == "preview" and not report["echomimic_preview"]:
            missing.append("EchoMimicV3-preview weights & wav2vec2-base-960h")
        if missing:
            joined = ", ".join(missing)
            raise RuntimeError(
                f"Missing required EchoMimicV3 assets ({joined}). "
                f"Run: python scripts/setup_models.py --mode {mode}"
            )

    def render(
        self,
        request: AvatarRenderRequest,
        *,
        progress_callback: ProgressCallback | None = None,
        log_callback: LogCallback | None = None,
    ) -> Path:
        if not request.image_path.is_file():
            raise FileNotFoundError(f"Avatar photo not found: {request.image_path}")
        if not request.audio_path.is_file():
            raise FileNotFoundError(f"Input WAV audio not found: {request.audio_path}")

        self.validate_installation(request.mode)
        request.output_video_path.parent.mkdir(parents=True, exist_ok=True)

        if request.mode == "preview":
            return self._render_preview(
                request, progress_callback=progress_callback, log_callback=log_callback
            )
        return self._render_flash(
            request, progress_callback=progress_callback, log_callback=log_callback
        )

    def _render_preview(
        self,
        request: AvatarRenderRequest,
        *,
        progress_callback: ProgressCallback | None = None,
        log_callback: LogCallback | None = None,
    ) -> Path:
        cmd = build_preview_command(self.paths, request=request)
        if progress_callback:
            progress_callback(0.05, "Loading EchoMimicV3-preview weights...")
        if log_callback:
            log_callback(f"[avatar] Launching EchoMimicV3-preview ({request.resolution}px)")

        window_state = {"current": 1, "total": 1}

        def on_line(line: str) -> None:
            win = parse_window_progress(line)
            if win is not None:
                window_state["current"], window_state["total"] = win
                if progress_callback:
                    base_frac = 0.1 + 0.85 * ((win[0] - 1) / win[1])
                    progress_callback(
                        base_frac,
                        f"EchoMimicV3-preview: window {win[0]}/{win[1]}...",
                    )
                return
            step = parse_step_progress(line)
            if step is not None and progress_callback:
                w_cur, w_tot = window_state["current"], window_state["total"]
                win_frac = ((w_cur - 1) + (step[0] / step[1])) / w_tot
                overall = min(0.95, 0.1 + 0.85 * win_frac)
                progress_callback(
                    overall,
                    f"EchoMimicV3-preview: window {w_cur}/{w_tot}, step {step[0]}/{step[1]}",
                )

        run_streaming_subprocess(
            cmd,
            cwd=self.paths.echomimic_dir,
            log_callback=log_callback,
            line_callback=on_line,
        )
        if not request.output_video_path.is_file():
            raise RuntimeError(
                f"EchoMimicV3-preview completed without producing {request.output_video_path}"
            )
        if progress_callback:
            progress_callback(1.0, "EchoMimicV3-preview render complete.")
        return request.output_video_path

    def _render_flash(
        self,
        request: AvatarRenderRequest,
        *,
        progress_callback: ProgressCallback | None = None,
        log_callback: LogCallback | None = None,
    ) -> Path:
        duration = get_wav_duration_seconds(request.audio_path)
        chunks = plan_audio_chunks(duration, max_chunk_seconds=request.chunk_seconds)
        total_chunks = len(chunks)

        if log_callback:
            log_callback(
                f"[avatar] Launching EchoMimicV3-Flash: {duration:.2f}s audio "
                f"across {total_chunks} chunk(s) at {request.resolution}px"
            )

        with tempfile.TemporaryDirectory(prefix="echomimic_flash_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            if total_chunks == 1:
                video_len = align_video_length(duration, fps=request.fps)
                save_dir = tmp_dir / "out"
                save_dir.mkdir(parents=True, exist_ok=True)
                cmd = build_flash_command(
                    self.paths,
                    image_path=request.image_path,
                    audio_path=request.audio_path,
                    save_dir=save_dir,
                    video_length=video_len,
                    request=request,
                )
                if progress_callback:
                    progress_callback(0.05, "Rendering EchoMimicV3-Flash (chunk 1/1)...")

                def on_single_line(line: str) -> None:
                    step = parse_step_progress(line)
                    if step is not None and progress_callback:
                        frac = min(0.95, 0.1 + 0.85 * (step[0] / step[1]))
                        progress_callback(
                            frac,
                            f"EchoMimicV3-Flash: chunk 1/1, step {step[0]}/{step[1]}",
                        )

                run_streaming_subprocess(
                    cmd,
                    cwd=self.paths.echomimic_dir,
                    log_callback=log_callback,
                    line_callback=on_single_line,
                )
                rendered = save_dir / f"{request.image_path.stem}_output.mp4"
                if not rendered.is_file():
                    mp4s = list(save_dir.glob("*.mp4"))
                    if not mp4s:
                        raise RuntimeError("EchoMimicV3-Flash did not produce an MP4 output.")
                    rendered = mp4s[0]
                shutil.copy2(rendered, request.output_video_path)
                if progress_callback:
                    progress_callback(1.0, "EchoMimicV3-Flash render complete.")
                return request.output_video_path

            # Multi-chunk path for 15-60s clips: chain last rendered frame -> next chunk
            chunk_videos: list[Path] = []
            current_ref = request.image_path

            for idx, (start, end) in enumerate(chunks):
                chunk_num = idx + 1
                chunk_dur = end - start
                if progress_callback:
                    progress_callback(
                        0.05 + 0.85 * (idx / total_chunks),
                        f"EchoMimicV3-Flash: preparing chunk {chunk_num}/{total_chunks}...",
                    )
                if log_callback:
                    log_callback(
                        f"[avatar] Chunk {chunk_num}/{total_chunks}: "
                        f"{start:.2f}s..{end:.2f}s ({chunk_dur:.2f}s)"
                    )

                chunk_wav = tmp_dir / f"chunk_{idx:03d}.wav"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-ss",
                        f"{start:.3f}",
                        "-t",
                        f"{chunk_dur:.3f}",
                        "-i",
                        str(request.audio_path),
                        "-acodec",
                        "pcm_s16le",
                        str(chunk_wav),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

                chunk_out_dir = tmp_dir / f"render_{idx:03d}"
                chunk_out_dir.mkdir(parents=True, exist_ok=True)
                video_len = align_video_length(chunk_dur, fps=request.fps)
                cmd = build_flash_command(
                    self.paths,
                    image_path=current_ref,
                    audio_path=chunk_wav,
                    save_dir=chunk_out_dir,
                    video_length=video_len,
                    request=request,
                )

                def on_chunk_line(line: str, c_idx: int = idx, c_num: int = chunk_num) -> None:
                    step = parse_step_progress(line)
                    if step is not None and progress_callback:
                        chunk_frac = (c_idx + (step[0] / step[1])) / total_chunks
                        overall = min(0.90, 0.05 + 0.85 * chunk_frac)
                        progress_callback(
                            overall,
                            f"EchoMimicV3-Flash: chunk {c_num}/{total_chunks}, "
                            f"step {step[0]}/{step[1]}",
                        )

                run_streaming_subprocess(
                    cmd,
                    cwd=self.paths.echomimic_dir,
                    log_callback=log_callback,
                    line_callback=on_chunk_line,
                )

                rendered = chunk_out_dir / f"{current_ref.stem}_output.mp4"
                if not rendered.is_file():
                    mp4s = list(chunk_out_dir.glob("*.mp4"))
                    if not mp4s:
                        raise RuntimeError(
                            f"EchoMimicV3-Flash chunk {idx} did not produce an MP4 output."
                        )
                    rendered = mp4s[0]
                chunk_videos.append(rendered)

                # Extract final frame as next chunk's reference for smooth continuity
                if idx < total_chunks - 1:
                    next_ref = tmp_dir / f"frame_{idx:03d}.png"
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-y",
                            "-sseof",
                            "-0.1",
                            "-i",
                            str(rendered),
                            "-update",
                            "1",
                            "-q:v",
                            "1",
                            str(next_ref),
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    if next_ref.is_file():
                        current_ref = next_ref

            if progress_callback:
                progress_callback(0.92, "Stitching chunks and muxing 48 kHz audio...")
            if log_callback:
                log_callback("[avatar] Stitching rendered chunks and muxing original WAV audio...")

            concat_list = tmp_dir / "concat.txt"
            concat_list.write_text(
                "\n".join(f"file '{video.resolve()}'" for video in chunk_videos) + "\n",
                encoding="utf-8",
            )
            stitched_video = tmp_dir / "stitched_no_audio.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list),
                    "-an",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(stitched_video),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            # Mux the clean full-length 48 kHz WAV audio onto the stitched video
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(stitched_video),
                    "-i",
                    str(request.audio_path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                    str(request.output_video_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if progress_callback:
                progress_callback(1.0, "EchoMimicV3-Flash render complete.")
            return request.output_video_path
