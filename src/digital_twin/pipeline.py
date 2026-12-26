"""End-to-end local presentation pipeline orchestrator and headless CLI."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from digital_twin.avatar import (
    AvatarRenderRequest,
    EchoMimicV3Runner,
    LogCallback,
    ProgressCallback,
    get_wav_duration_seconds,
)
from digital_twin.config import (
    DEFAULT_AVATAR_PROMPT,
    DEFAULT_NEGATIVE_PROMPT,
    AvatarMode,
    VoiceCloningMode,
    WorkspacePaths,
    detect_gpu_info,
)
from digital_twin.profiles import ProfileStore, slugify
from digital_twin.tts import TTSRequest, VoxCPM2Engine


@dataclass
class RunMetadata:
    """Structured metadata saved alongside every generated presentation run."""

    run_id: str
    created_at: str
    voice_profile: str
    avatar_profile: str
    script_path: str
    audio_path: str
    video_path: str | None
    cloning_strategy: str
    style_prompt: str
    avatar_mode: str
    avatar_prompt: str
    resolution: int
    fps: int
    seed: int
    audio_duration_seconds: float | None
    gpu_backend: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DigitalTwinPipeline:
    """Coordinates VoxCPM2 voice cloning -> VRAM release -> EchoMimicV3 avatar rendering."""

    def __init__(
        self,
        paths: WorkspacePaths | None = None,
        *,
        tts_engine: VoxCPM2Engine | None = None,
        avatar_runner: EchoMimicV3Runner | None = None,
    ) -> None:
        self.paths = paths or WorkspacePaths.discover()
        self.paths.ensure_runtime_dirs()
        self.profiles = ProfileStore(self.paths)
        self.tts = tts_engine or VoxCPM2Engine(self.paths)
        self.avatar = avatar_runner or EchoMimicV3Runner(self.paths)

    def create_run_dir(self, label: str = "presentation") -> tuple[str, Path]:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        try:
            short_slug = slugify(label)[:32]
        except ValueError:
            short_slug = "presentation"
        run_id = f"{timestamp}_{short_slug}"
        run_dir = self.paths.outputs_dir / run_id
        suffix = 1
        while run_dir.exists():
            run_id = f"{timestamp}_{short_slug}_{suffix}"
            run_dir = self.paths.outputs_dir / run_id
            suffix += 1
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_id, run_dir

    def generate_audio(
        self,
        *,
        text: str,
        voice_profile: str,
        avatar_profile: str = "",
        style_prompt: str = "",
        cloning_mode: VoiceCloningMode = "auto",
        cfg_value: float = 2.0,
        inference_timesteps: int = 10,
        seed: int = 42,
        run_label: str = "presentation",
        progress_callback: ProgressCallback | None = None,
        log_callback: LogCallback | None = None,
    ) -> tuple[Path, Path, RunMetadata]:
        """Stage 1: synthesize cloned voiceover WAV into a new structured output folder."""
        voice = self.profiles.get_voice_profile(voice_profile)
        run_id, run_dir = self.create_run_dir(run_label or voice.slug)

        script_file = run_dir / "script.txt"
        script_file.write_text(text.strip() + "\n", encoding="utf-8")

        if progress_callback:
            progress_callback(0.1, f"Synthesizing cloned audio with VoxCPM2 ({voice.name})...")
        if log_callback:
            log_callback(
                f"[tts] Loading VoxCPM2 for profile '{voice.slug}' (mode={cloning_mode})..."
            )

        audio_file = run_dir / "audio.wav"
        tts_req = TTSRequest(
            text=text,
            reference_audio=voice.audio_path,
            reference_transcript=voice.transcript,
            style_prompt=style_prompt,
            cloning_mode=cloning_mode,
            cfg_value=cfg_value,
            inference_timesteps=inference_timesteps,
            seed=seed,
        )
        audio_path, sample_rate, strategy = self.tts.synthesize(
            tts_req, audio_file, unload_after=True
        )
        duration = get_wav_duration_seconds(audio_path)

        if log_callback:
            log_callback(
                f"[tts] Synthesized {duration:.2f}s audio at {sample_rate} Hz "
                f"(strategy={strategy}); GPU VRAM released."
            )
        if progress_callback:
            progress_callback(1.0, f"Voiceover ready ({duration:.1f}s).")

        gpu = detect_gpu_info()
        metadata = RunMetadata(
            run_id=run_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            voice_profile=voice.slug,
            avatar_profile=avatar_profile,
            script_path=str(script_file),
            audio_path=str(audio_path),
            video_path=None,
            cloning_strategy=strategy,
            style_prompt=style_prompt.strip(),
            avatar_mode="pending",
            avatar_prompt="",
            resolution=512,
            fps=25,
            seed=seed,
            audio_duration_seconds=round(duration, 2),
            gpu_backend=gpu.backend,
        )
        self._write_metadata(run_dir, metadata)
        return run_dir, audio_path, metadata

    def render_video(
        self,
        *,
        run_dir: Path,
        audio_path: Path,
        avatar_profile: str,
        mode: AvatarMode = "flash",
        avatar_prompt: str = DEFAULT_AVATAR_PROMPT,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        resolution: int = 512,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        audio_guidance_scale: float | None = None,
        seed: int = 43,
        fps: int = 25,
        chunk_seconds: float = 5.0,
        partial_video_length: int = 81,
        overlap_video_length: int = 8,
        progress_callback: ProgressCallback | None = None,
        log_callback: LogCallback | None = None,
    ) -> tuple[Path, RunMetadata]:
        """Stage 2: render talking-body MP4 from an existing WAV audio file."""
        avatar = self.profiles.get_avatar_profile(avatar_profile)
        video_file = run_dir / "video.mp4"

        req = AvatarRenderRequest(
            image_path=avatar.image_path,
            audio_path=audio_path,
            output_video_path=video_file,
            mode=mode,
            prompt=avatar_prompt.strip() or DEFAULT_AVATAR_PROMPT,
            negative_prompt=negative_prompt.strip() or DEFAULT_NEGATIVE_PROMPT,
            resolution=resolution,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            audio_guidance_scale=audio_guidance_scale,
            seed=seed,
            fps=fps,
            chunk_seconds=chunk_seconds,
            partial_video_length=partial_video_length,
            overlap_video_length=overlap_video_length,
        )
        rendered_video = self.avatar.render(
            req,
            progress_callback=progress_callback,
            log_callback=log_callback,
        )

        meta_file = run_dir / "metadata.json"
        if meta_file.is_file():
            raw = json.loads(meta_file.read_text(encoding="utf-8"))
        else:
            raw = {
                "run_id": run_dir.name,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "voice_profile": "",
                "script_path": str(run_dir / "script.txt"),
                "cloning_strategy": "external_audio",
                "style_prompt": "",
                "audio_duration_seconds": round(get_wav_duration_seconds(audio_path), 2),
                "gpu_backend": detect_gpu_info().backend,
            }

        raw.update(
            {
                "avatar_profile": avatar.slug,
                "audio_path": str(audio_path),
                "video_path": str(rendered_video),
                "avatar_mode": mode,
                "avatar_prompt": req.prompt,
                "resolution": resolution,
                "fps": fps,
                "seed": seed,
            }
        )
        metadata = RunMetadata(**raw)
        self._write_metadata(run_dir, metadata)
        return rendered_video, metadata

    def generate_full_video(
        self,
        *,
        text: str,
        voice_profile: str,
        avatar_profile: str,
        style_prompt: str = "",
        cloning_mode: VoiceCloningMode = "auto",
        tts_cfg_value: float = 2.0,
        tts_timesteps: int = 10,
        tts_seed: int = 42,
        avatar_mode: AvatarMode = "flash",
        avatar_prompt: str = DEFAULT_AVATAR_PROMPT,
        resolution: int = 512,
        avatar_steps: int | None = None,
        guidance_scale: float | None = None,
        audio_guidance_scale: float | None = None,
        avatar_seed: int = 43,
        chunk_seconds: float = 5.0,
        partial_video_length: int = 81,
        run_label: str = "presentation",
        progress_callback: ProgressCallback | None = None,
        log_callback: LogCallback | None = None,
    ) -> tuple[Path, Path, Path, RunMetadata]:
        """Run Stage 1 (VoxCPM2) -> VRAM release -> Stage 2 (EchoMimicV3) end-to-end."""

        def stage1_progress(frac: float, msg: str) -> None:
            if progress_callback:
                progress_callback(0.18 * frac, f"Stage 1/2: {msg}")

        def stage2_progress(frac: float, msg: str) -> None:
            if progress_callback:
                progress_callback(0.20 + 0.80 * frac, f"Stage 2/2: {msg}")

        run_dir, audio_path, _ = self.generate_audio(
            text=text,
            voice_profile=voice_profile,
            avatar_profile=avatar_profile,
            style_prompt=style_prompt,
            cloning_mode=cloning_mode,
            cfg_value=tts_cfg_value,
            inference_timesteps=tts_timesteps,
            seed=tts_seed,
            run_label=run_label,
            progress_callback=stage1_progress,
            log_callback=log_callback,
        )
        video_path, metadata = self.render_video(
            run_dir=run_dir,
            audio_path=audio_path,
            avatar_profile=avatar_profile,
            mode=avatar_mode,
            avatar_prompt=avatar_prompt,
            resolution=resolution,
            num_inference_steps=avatar_steps,
            guidance_scale=guidance_scale,
            audio_guidance_scale=audio_guidance_scale,
            seed=avatar_seed,
            chunk_seconds=chunk_seconds,
            partial_video_length=partial_video_length,
            progress_callback=stage2_progress,
            log_callback=log_callback,
        )
        return run_dir, audio_path, video_path, metadata

    def list_history(self, limit: int = 30) -> list[dict[str, Any]]:
        """List recent presentation runs sorted newest-first."""
        if not self.paths.outputs_dir.is_dir():
            return []
        entries: list[dict[str, Any]] = []
        for meta_path in sorted(self.paths.outputs_dir.glob("*/metadata.json"), reverse=True):
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                data["run_dir"] = str(meta_path.parent)
                entries.append(data)
            except json.JSONDecodeError:
                continue
            if len(entries) >= limit:
                break
        return entries

    @staticmethod
    def _write_metadata(run_dir: Path, metadata: RunMetadata) -> None:
        (run_dir / "metadata.json").write_text(
            json.dumps(metadata.to_dict(), indent=2),
            encoding="utf-8",
        )


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="digital-twin-cli",
        description="100% local voice cloning (VoxCPM2) + talking-body avatar (EchoMimicV3) CLI.",
    )
    parser.add_argument("--root", type=Path, default=None, help="Workspace root override.")
    parser.add_argument("--voice", required=True, help="Saved voice profile name or slug.")
    parser.add_argument("--avatar", default="", help="Saved avatar profile name or slug.")
    script_group = parser.add_mutually_exclusive_group(required=True)
    script_group.add_argument("--text", type=str, help="Presentation script text.")
    script_group.add_argument("--script-file", type=Path, help="Path to a UTF-8 script text file.")
    parser.add_argument(
        "--style",
        type=str,
        default="",
        help="Optional speaking-style control prompt for VoxCPM2 controllable cloning.",
    )
    parser.add_argument(
        "--cloning-mode",
        choices=["auto", "ultimate", "controllable"],
        default="auto",
        help="VoxCPM2 cloning strategy (default: auto).",
    )
    parser.add_argument(
        "--mode",
        choices=["flash", "preview"],
        default="flash",
        help="EchoMimicV3 render mode: flash (fast 8-step) or preview (15-25 step high quality).",
    )
    parser.add_argument(
        "--avatar-prompt",
        type=str,
        default=DEFAULT_AVATAR_PROMPT,
        help="Gesture/delivery prompt passed to EchoMimicV3.",
    )
    parser.add_argument("--resolution", type=int, default=512, choices=[512, 768])
    parser.add_argument("--steps", type=int, default=None, help="EchoMimicV3 sampling steps.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument(
        "--chunk-seconds", type=float, default=5.0, help="Flash chunk duration (s)."
    )
    parser.add_argument(
        "--audio-only",
        action="store_true",
        help="Run Stage 1 (VoxCPM2 voiceover) only and skip video rendering.",
    )
    parser.add_argument("--label", type=str, default="presentation", help="Output folder slug.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    script_text = args.script_file.read_text(encoding="utf-8") if args.script_file else args.text
    pipeline = DigitalTwinPipeline(WorkspacePaths.discover(args.root))

    def cli_log(line: str) -> None:
        print(line, flush=True)

    if args.audio_only:
        run_dir, audio_path, meta = pipeline.generate_audio(
            text=script_text,
            voice_profile=args.voice,
            avatar_profile=args.avatar,
            style_prompt=args.style,
            cloning_mode=args.cloning_mode,
            seed=args.seed,
            run_label=args.label,
            log_callback=cli_log,
        )
        print(f"Generated audio ({meta.audio_duration_seconds}s) in {run_dir}: {audio_path}")
        return 0

    if not args.avatar:
        parser.error("--avatar is required unless --audio-only is set.")

    run_dir, audio_path, video_path, meta = pipeline.generate_full_video(
        text=script_text,
        voice_profile=args.voice,
        avatar_profile=args.avatar,
        style_prompt=args.style,
        cloning_mode=args.cloning_mode,
        tts_seed=args.seed,
        avatar_mode=args.mode,
        avatar_prompt=args.avatar_prompt,
        resolution=args.resolution,
        avatar_steps=args.steps,
        avatar_seed=args.seed + 1,
        chunk_seconds=args.chunk_seconds,
        run_label=args.label,
        log_callback=cli_log,
    )
    print(f"Run folder : {run_dir}")
    print(f"Audio      : {audio_path} ({meta.audio_duration_seconds}s)")
    print(f"Video      : {video_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
