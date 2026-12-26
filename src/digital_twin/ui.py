"""Local Gradio Web UI for Digital Twin Studio (VoxCPM2 + EchoMimicV3)."""

from __future__ import annotations

import argparse
import json
import queue
import threading
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, TypeVar

import gradio as gr

from digital_twin.config import (
    DEFAULT_AVATAR_PROMPT,
    WorkspacePaths,
    detect_gpu_info,
)
from digital_twin.pipeline import DigitalTwinPipeline

T = TypeVar("T")
MAX_LOG_LINES = 200


def _format_readiness_banner(paths: WorkspacePaths) -> str:
    gpu = detect_gpu_info()
    readiness = paths.readiness_report()
    vox_status = "Ready" if readiness["voxcpm2"] else "Downloads on first run / run setup"
    badges = [
        f"**VoxCPM2:** {vox_status}",
        f"**EchoMimicV3 Repo:** {'Ready' if readiness['echomimic_repo'] else 'Missing'}",
        f"**Flash Weights:** {'Ready' if readiness['echomimic_flash'] else 'Missing'}",
        f"**Preview Weights:** {'Ready' if readiness['echomimic_preview'] else 'Missing'}",
    ]
    missing_video = not (readiness["echomimic_repo"] and readiness["wan_base"])
    hint = (
        "\n\n> **Setup needed for video rendering:** Run "
        "`python scripts/setup_models.py --mode flash` (or `--mode all`) "
        "in the dev container terminal."
        if missing_video
        else ""
    )
    return f"**Compute:** {gpu.summary()}  \n" + " | ".join(badges) + hint


def _estimate_duration_label(text: str) -> str:
    words = len(text.split())
    est_seconds = round(words / 2.5) if words else 0
    return f"{words} words (~{est_seconds}s estimated speech)"


def _run_with_live_events(
    worker: Callable[[Callable[[float, str], None], Callable[[str], None]], T],
) -> Generator[tuple[str, Any], None, None]:
    """Run a blocking pipeline call in a background thread and stream progress/log events.

    Yields:
        ("progress", (fraction, description, accumulated_logs))
        ("log", (status_text, accumulated_logs))
        ("done", (result, accumulated_logs))
    """
    events: queue.Queue[tuple[str, Any]] = queue.Queue()
    logs: list[str] = []
    last_status = "Starting..."

    def on_progress(fraction: float, message: str) -> None:
        events.put(("progress", (fraction, message)))

    def on_log(line: str) -> None:
        events.put(("log", line))

    def target() -> None:
        try:
            result = worker(on_progress, on_log)
            events.put(("done", result))
        except Exception as exc:
            events.put(("error", exc))

    thread = threading.Thread(target=target, daemon=True)
    thread.start()

    while True:
        kind, payload = events.get()
        if kind == "log":
            logs.append(str(payload))
            if len(logs) > MAX_LOG_LINES:
                del logs[:-MAX_LOG_LINES]
            yield ("log", (last_status, "\n".join(logs)))
        elif kind == "progress":
            frac, msg = payload
            last_status = msg
            yield ("progress", (frac, msg, "\n".join(logs)))
        elif kind == "error":
            thread.join(timeout=1.0)
            raise payload
        elif kind == "done":
            thread.join(timeout=1.0)
            yield ("done", (payload, "\n".join(logs)))
            return


def create_app(paths: WorkspacePaths | None = None) -> gr.Blocks:
    """Build the Gradio Digital Twin Studio application."""
    ws = paths or WorkspacePaths.discover()
    pipeline = DigitalTwinPipeline(ws)

    def voice_choices() -> list[tuple[str, str]]:
        return [(f"{p.name} ({p.slug})", p.slug) for p in pipeline.profiles.list_voice_profiles()]

    def avatar_choices() -> list[tuple[str, str]]:
        return [(f"{p.name} ({p.slug})", p.slug) for p in pipeline.profiles.list_avatar_profiles()]

    def history_choices() -> list[tuple[str, str]]:
        items = pipeline.list_history()
        return [
            (
                f"{item['run_id']} — {item.get('avatar_mode', 'audio')} "
                f"({item.get('audio_duration_seconds') or '?'}s)",
                item["run_dir"],
            )
            for item in items
        ]

    def on_select_voice(slug: str | None) -> tuple[str | None, str]:
        if not slug:
            return None, ""
        try:
            profile = pipeline.profiles.get_voice_profile(slug)
            return str(profile.audio_path), profile.transcript
        except FileNotFoundError:
            return None, ""

    def on_select_avatar(slug: str | None) -> str | None:
        if not slug:
            return None
        try:
            profile = pipeline.profiles.get_avatar_profile(slug)
            return str(profile.image_path)
        except FileNotFoundError:
            return None

    def on_preview_audio(
        voice_slug: str,
        avatar_slug: str,
        script: str,
        cloning_mode: str,
        style_prompt: str,
        tts_cfg: float,
        tts_steps: int,
        tts_seed: int,
        run_label: str,
        progress: gr.Progress = gr.Progress(),  # noqa: B008
    ):
        if not voice_slug:
            raise gr.Error("Select or create a voice profile first.")
        if not script or not script.strip():
            raise gr.Error("Enter a presentation script before generating audio.")

        def work(on_prog, on_log):
            return pipeline.generate_audio(
                text=script,
                voice_profile=voice_slug,
                avatar_profile=avatar_slug or "",
                style_prompt=style_prompt,
                cloning_mode=cloning_mode,  # type: ignore[arg-type]
                cfg_value=tts_cfg,
                inference_timesteps=int(tts_steps),
                seed=int(tts_seed),
                run_label=run_label or "presentation",
                progress_callback=on_prog,
                log_callback=on_log,
            )

        for kind, payload in _run_with_live_events(work):
            if kind == "progress":
                frac, msg, log_text = payload
                progress(frac, desc=msg)
                yield gr.update(), gr.update(), f"**Status:** {msg}", log_text, gr.update()
            elif kind == "log":
                msg, log_text = payload
                yield gr.update(), gr.update(), f"**Status:** {msg}", log_text, gr.update()
            elif kind == "done":
                (run_dir, audio_path, meta), log_text = payload
                progress(1.0, desc="Audio ready")
                status = (
                    f"Audio ready ({meta.audio_duration_seconds}s, "
                    f"strategy: `{meta.cloning_strategy}`). Saved to `{run_dir}`."
                )
                yield (
                    str(audio_path),
                    str(run_dir),
                    status,
                    log_text,
                    gr.update(choices=history_choices()),
                )

    def on_render_video_from_preview(
        run_dir_str: str,
        preview_audio: str | None,
        avatar_slug: str,
        avatar_mode: str,
        avatar_prompt: str,
        resolution: int,
        avatar_steps: int,
        guidance_scale: float,
        audio_guidance_scale: float,
        avatar_seed: int,
        chunk_seconds: float,
        partial_video_length: int,
        progress: gr.Progress = gr.Progress(),  # noqa: B008
    ):
        if not avatar_slug:
            raise gr.Error("Select or create an avatar profile first.")
        if not preview_audio or not Path(preview_audio).is_file():
            raise gr.Error("Generate a preview audio clip first (or use One-Click Generate).")

        run_dir = Path(run_dir_str) if run_dir_str else pipeline.create_run_dir("render")[1]

        def work(on_prog, on_log):
            return pipeline.render_video(
                run_dir=run_dir,
                audio_path=Path(preview_audio),
                avatar_profile=avatar_slug,
                mode=avatar_mode,  # type: ignore[arg-type]
                avatar_prompt=avatar_prompt,
                resolution=int(resolution),
                num_inference_steps=int(avatar_steps),
                guidance_scale=float(guidance_scale),
                audio_guidance_scale=float(audio_guidance_scale),
                seed=int(avatar_seed),
                chunk_seconds=float(chunk_seconds),
                partial_video_length=int(partial_video_length),
                progress_callback=on_prog,
                log_callback=on_log,
            )

        for kind, payload in _run_with_live_events(work):
            if kind == "progress":
                frac, msg, log_text = payload
                progress(frac, desc=msg)
                yield gr.update(), f"**Status:** {msg}", log_text, gr.update()
            elif kind == "log":
                msg, log_text = payload
                yield gr.update(), f"**Status:** {msg}", log_text, gr.update()
            elif kind == "done":
                (video_path, meta), log_text = payload
                progress(1.0, desc="Video rendered")
                status = (
                    f"Video rendered ({meta.avatar_mode}, {meta.resolution}px) -> `{video_path}`"
                )
                yield (
                    str(video_path),
                    status,
                    log_text,
                    gr.update(choices=history_choices()),
                )

    def on_generate_full_video(
        voice_slug: str,
        avatar_slug: str,
        script: str,
        cloning_mode: str,
        style_prompt: str,
        tts_cfg: float,
        tts_steps: int,
        tts_seed: int,
        avatar_mode: str,
        avatar_prompt: str,
        resolution: int,
        avatar_steps: int,
        guidance_scale: float,
        audio_guidance_scale: float,
        avatar_seed: int,
        chunk_seconds: float,
        partial_video_length: int,
        run_label: str,
        progress: gr.Progress = gr.Progress(),  # noqa: B008
    ):
        if not voice_slug:
            raise gr.Error("Select or create a voice profile first.")
        if not avatar_slug:
            raise gr.Error("Select or create an avatar profile first.")
        if not script or not script.strip():
            raise gr.Error("Enter a presentation script first.")

        def work(on_prog, on_log):
            return pipeline.generate_full_video(
                text=script,
                voice_profile=voice_slug,
                avatar_profile=avatar_slug,
                style_prompt=style_prompt,
                cloning_mode=cloning_mode,  # type: ignore[arg-type]
                tts_cfg_value=float(tts_cfg),
                tts_timesteps=int(tts_steps),
                tts_seed=int(tts_seed),
                avatar_mode=avatar_mode,  # type: ignore[arg-type]
                avatar_prompt=avatar_prompt,
                resolution=int(resolution),
                avatar_steps=int(avatar_steps),
                guidance_scale=float(guidance_scale),
                audio_guidance_scale=float(audio_guidance_scale),
                avatar_seed=int(avatar_seed),
                chunk_seconds=float(chunk_seconds),
                partial_video_length=int(partial_video_length),
                run_label=run_label or "presentation",
                progress_callback=on_prog,
                log_callback=on_log,
            )

        for kind, payload in _run_with_live_events(work):
            if kind == "progress":
                frac, msg, log_text = payload
                progress(frac, desc=msg)
                yield (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    f"**Status:** {msg}",
                    log_text,
                    gr.update(),
                )
            elif kind == "log":
                msg, log_text = payload
                yield (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    f"**Status:** {msg}",
                    log_text,
                    gr.update(),
                )
            elif kind == "done":
                (run_dir, audio_path, video_path, meta), log_text = payload
                progress(1.0, desc="Presentation complete")
                status = (
                    f"Completed full presentation ({meta.audio_duration_seconds}s, "
                    f"`{meta.avatar_mode}`) in `{run_dir}`."
                )
                yield (
                    str(audio_path),
                    str(video_path),
                    str(run_dir),
                    status,
                    log_text,
                    gr.update(choices=history_choices()),
                )

    def on_save_voice(name: str, audio_file: str | None, transcript: str, notes: str):
        if not name or not name.strip():
            raise gr.Error("Enter a name for the voice profile.")
        if not audio_file:
            raise gr.Error("Upload or record a 10–30 second clean voice clip first.")
        try:
            profile, validation = pipeline.profiles.save_voice_profile_with_validation(
                name=name,
                audio_source=audio_file,
                transcript=transcript,
                notes=notes,
                normalize_wav=True,
            )
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

        dur = validation.metrics.get("duration_seconds", "?")
        sr = validation.metrics.get("sample_rate_hz", "?")
        summary = (
            f"Saved voice profile **{profile.name}** (`{profile.slug}`, {dur}s @ {sr} Hz).\n\n"
            f"{validation.format_markdown()}"
        )
        choices = voice_choices()
        return (
            summary,
            gr.update(choices=choices, value=profile.slug),
            gr.update(choices=choices, value=profile.slug),
        )

    def on_delete_voice(slug: str):
        if not slug:
            return "No voice profile selected.", gr.update(), gr.update()
        pipeline.profiles.delete_voice_profile(slug)
        choices = voice_choices()
        next_val = choices[0][1] if choices else None
        return (
            f"Deleted voice profile `{slug}`.",
            gr.update(choices=choices, value=next_val),
            gr.update(choices=choices, value=next_val),
        )

    def on_save_avatar(name: str, image_file: str | None, notes: str):
        if not name or not name.strip():
            raise gr.Error("Enter a name for the avatar profile.")
        if not image_file:
            raise gr.Error("Upload a half-body reference portrait photo first.")
        try:
            profile, validation = pipeline.profiles.save_avatar_profile_with_validation(
                name=name,
                image_source=image_file,
                notes=notes,
            )
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

        w = validation.metrics.get("width", "?")
        h = validation.metrics.get("height", "?")
        faces = validation.metrics.get("faces_detected")
        face_note = f", faces detected: {faces}" if faces is not None else ""
        summary = (
            f"Saved avatar profile **{profile.name}** (`{profile.slug}`, {w}x{h}{face_note}).\n\n"
            f"{validation.format_markdown()}"
        )
        choices = avatar_choices()
        return (
            summary,
            gr.update(choices=choices, value=profile.slug),
            gr.update(choices=choices, value=profile.slug),
        )

    def on_delete_avatar(slug: str):
        if not slug:
            return "No avatar profile selected.", gr.update(), gr.update()
        pipeline.profiles.delete_avatar_profile(slug)
        choices = avatar_choices()
        next_val = choices[0][1] if choices else None
        return (
            f"Deleted avatar profile `{slug}`.",
            gr.update(choices=choices, value=next_val),
            gr.update(choices=choices, value=next_val),
        )

    def on_load_history(run_dir_str: str | None):
        if not run_dir_str:
            return None, None, "", "{}"
        run_dir = Path(run_dir_str)
        meta_path = run_dir / "metadata.json"
        script_path = run_dir / "script.txt"
        audio_path = run_dir / "audio.wav"
        video_path = run_dir / "video.mp4"
        meta_text = (
            json.dumps(json.loads(meta_path.read_text(encoding="utf-8")), indent=2)
            if meta_path.is_file()
            else "{}"
        )
        script_text = script_path.read_text(encoding="utf-8") if script_path.is_file() else ""
        return (
            str(video_path) if video_path.is_file() else None,
            str(audio_path) if audio_path.is_file() else None,
            script_text,
            meta_text,
        )

    with gr.Blocks(title="Digital Twin Studio — Local AI Clone") as app:
        gr.Markdown("# Digital Twin Studio (100% Local)")
        readiness_md = gr.Markdown(_format_readiness_banner(ws))
        active_run_dir = gr.State("")

        with gr.Tabs():
            # -------------------- Tab 1: Studio --------------------
            with gr.Tab("Studio"):
                with gr.Row():
                    with gr.Column(scale=1):
                        voice_dropdown = gr.Dropdown(
                            label="Voice Profile",
                            choices=voice_choices(),
                            interactive=True,
                        )
                        voice_ref_preview = gr.Audio(
                            label="Saved Reference Audio",
                            interactive=False,
                        )
                        voice_ref_transcript = gr.Textbox(
                            label="Saved Reference Transcript",
                            interactive=False,
                            lines=2,
                        )
                    with gr.Column(scale=1):
                        avatar_dropdown = gr.Dropdown(
                            label="Avatar Profile",
                            choices=avatar_choices(),
                            interactive=True,
                        )
                        avatar_ref_preview = gr.Image(
                            label="Reference Portrait",
                            interactive=False,
                            height=240,
                        )

                script_input = gr.Textbox(
                    label="Presentation Script (target 15–60 seconds)",
                    placeholder=(
                        "Hi everyone, welcome to this presentation. Today I want to walk you "
                        "through our local digital twin pipeline..."
                    ),
                    lines=5,
                )
                duration_estimate = gr.Markdown("0 words (~0s estimated speech)")
                run_label_input = gr.Textbox(
                    label="Run Label",
                    value="presentation",
                    placeholder="intro-video",
                )

                with gr.Accordion("Voice Cloning & Delivery Controls (VoxCPM2)", open=True):
                    with gr.Row():
                        cloning_mode_input = gr.Dropdown(
                            label="Cloning Mode",
                            choices=["auto", "ultimate", "controllable"],
                            value="auto",
                            info=(
                                "auto: uses Controllable Cloning when a style prompt is set, "
                                "else Ultimate Cloning when a reference transcript is saved."
                            ),
                        )
                        style_prompt_input = gr.Textbox(
                            label="Speaking Style / Delivery Prompt (optional)",
                            placeholder="e.g., warm, confident presenter tone, slightly faster",
                        )
                    with gr.Row():
                        tts_cfg_input = gr.Slider(
                            label="TTS Guidance (CFG)",
                            minimum=1.0,
                            maximum=4.0,
                            value=2.0,
                            step=0.1,
                        )
                        tts_steps_input = gr.Slider(
                            label="TTS Inference Steps", minimum=4, maximum=25, value=10, step=1
                        )
                        tts_seed_input = gr.Number(label="TTS Seed", value=42, precision=0)

                with gr.Accordion("Avatar Animation Controls (EchoMimicV3)", open=True):
                    with gr.Row():
                        avatar_mode_input = gr.Radio(
                            label="EchoMimicV3 Checkpoint",
                            choices=[
                                ("Flash — Fast 8-step preview (12 GB+ VRAM)", "flash"),
                                ("Preview — High-quality half-body (24 GB+ VRAM)", "preview"),
                            ],
                            value="flash",
                        )
                        resolution_input = gr.Radio(
                            label="Resolution",
                            choices=[512, 768],
                            value=512,
                        )
                    avatar_prompt_input = gr.Textbox(
                        label="Gesture & Delivery Prompt",
                        value=DEFAULT_AVATAR_PROMPT,
                        lines=2,
                    )
                    with gr.Row():
                        avatar_steps_input = gr.Slider(
                            label="Diffusion Steps (8 for Flash, 15–25 for Preview)",
                            minimum=4,
                            maximum=30,
                            value=8,
                            step=1,
                        )
                        guidance_scale_input = gr.Slider(
                            label="Text CFG", minimum=1.0, maximum=8.0, value=6.0, step=0.2
                        )
                        audio_guidance_input = gr.Slider(
                            label="Audio CFG (lip sync)",
                            minimum=1.0,
                            maximum=4.0,
                            value=3.0,
                            step=0.1,
                        )
                    with gr.Row():
                        chunk_seconds_input = gr.Slider(
                            label="Flash Chunk Length (seconds)",
                            minimum=3.0,
                            maximum=8.0,
                            value=5.0,
                            step=0.5,
                        )
                        partial_len_input = gr.Slider(
                            label="Preview Window Length (frames)",
                            minimum=49,
                            maximum=129,
                            value=81,
                            step=8,
                        )
                        avatar_seed_input = gr.Number(label="Avatar Seed", value=43, precision=0)

                with gr.Row():
                    preview_audio_btn = gr.Button("1. Preview Cloned Audio (Fast)")
                    render_video_btn = gr.Button("2. Render Video from Preview Audio")
                    full_generate_btn = gr.Button(
                        "One-Click: Generate Full Video", variant="primary"
                    )

                status_md = gr.Markdown("")
                with gr.Accordion("Live Render Logs", open=False):
                    live_logs_out = gr.Textbox(
                        label="Subprocess Output",
                        lines=10,
                        max_lines=20,
                        interactive=False,
                    )
                with gr.Row():
                    generated_audio_out = gr.Audio(
                        label="Cloned Voiceover (48 kHz WAV)",
                        type="filepath",
                    )
                    generated_video_out = gr.Video(label="Rendered Presentation (MP4)")

            # -------------------- Tab 2: Profiles --------------------
            with gr.Tab("Profiles"), gr.Row():
                with gr.Column():
                    gr.Markdown("### Save Voice Profile")
                    new_voice_name = gr.Textbox(
                        label="Voice Profile Name", placeholder="e.g., My Studio Voice"
                    )
                    new_voice_audio = gr.Audio(
                        label="Reference Audio (10–30s clean speech — upload or record)",
                        sources=["upload", "microphone"],
                        type="filepath",
                    )
                    new_voice_transcript = gr.Textbox(
                        label="Exact Reference Transcript (recommended for Ultimate Cloning)",
                        lines=3,
                        placeholder="Type the exact words spoken in your reference clip...",
                    )
                    new_voice_notes = gr.Textbox(label="Notes (optional)")
                    save_voice_btn = gr.Button("Save Voice Profile", variant="primary")
                    delete_voice_dropdown = gr.Dropdown(
                        label="Existing Voice Profiles",
                        choices=voice_choices(),
                        interactive=True,
                    )
                    delete_voice_btn = gr.Button("Delete Selected Voice Profile")
                    voice_profile_status = gr.Markdown("")

                with gr.Column():
                    gr.Markdown("### Save Avatar Profile")
                    new_avatar_name = gr.Textbox(
                        label="Avatar Profile Name", placeholder="e.g., Half-Body Office Photo"
                    )
                    new_avatar_image = gr.Image(
                        label="Reference Portrait Photo (well-lit half-body framing works best)",
                        type="filepath",
                    )
                    new_avatar_notes = gr.Textbox(label="Notes (optional)")
                    save_avatar_btn = gr.Button("Save Avatar Profile", variant="primary")
                    delete_avatar_dropdown = gr.Dropdown(
                        label="Existing Avatar Profiles",
                        choices=avatar_choices(),
                        interactive=True,
                    )
                    delete_avatar_btn = gr.Button("Delete Selected Avatar Profile")
                    avatar_profile_status = gr.Markdown("")

            # -------------------- Tab 3: History --------------------
            with gr.Tab("History"):
                with gr.Row():
                    history_dropdown = gr.Dropdown(
                        label="Past Presentation Runs",
                        choices=history_choices(),
                        interactive=True,
                    )
                    refresh_history_btn = gr.Button("Refresh History")
                with gr.Row():
                    history_video = gr.Video(label="Rendered Video")
                    history_audio = gr.Audio(label="Voiceover Audio", type="filepath")
                history_script = gr.Textbox(label="Script", lines=4, interactive=False)
                history_metadata = gr.Code(label="Metadata (metadata.json)", language="json")

        # -------------------- Event Wiring --------------------
        script_input.change(
            fn=_estimate_duration_label, inputs=script_input, outputs=duration_estimate
        )
        voice_dropdown.change(
            fn=on_select_voice,
            inputs=voice_dropdown,
            outputs=[voice_ref_preview, voice_ref_transcript],
        )
        avatar_dropdown.change(
            fn=on_select_avatar,
            inputs=avatar_dropdown,
            outputs=avatar_ref_preview,
        )
        avatar_mode_input.change(
            fn=lambda mode: (8, 6.0, 3.0) if mode == "flash" else (20, 4.0, 2.5),
            inputs=avatar_mode_input,
            outputs=[avatar_steps_input, guidance_scale_input, audio_guidance_input],
        )

        preview_audio_btn.click(
            fn=on_preview_audio,
            inputs=[
                voice_dropdown,
                avatar_dropdown,
                script_input,
                cloning_mode_input,
                style_prompt_input,
                tts_cfg_input,
                tts_steps_input,
                tts_seed_input,
                run_label_input,
            ],
            outputs=[
                generated_audio_out,
                active_run_dir,
                status_md,
                live_logs_out,
                history_dropdown,
            ],
        )

        render_video_btn.click(
            fn=on_render_video_from_preview,
            inputs=[
                active_run_dir,
                generated_audio_out,
                avatar_dropdown,
                avatar_mode_input,
                avatar_prompt_input,
                resolution_input,
                avatar_steps_input,
                guidance_scale_input,
                audio_guidance_input,
                avatar_seed_input,
                chunk_seconds_input,
                partial_len_input,
            ],
            outputs=[generated_video_out, status_md, live_logs_out, history_dropdown],
        )

        full_generate_btn.click(
            fn=on_generate_full_video,
            inputs=[
                voice_dropdown,
                avatar_dropdown,
                script_input,
                cloning_mode_input,
                style_prompt_input,
                tts_cfg_input,
                tts_steps_input,
                tts_seed_input,
                avatar_mode_input,
                avatar_prompt_input,
                resolution_input,
                avatar_steps_input,
                guidance_scale_input,
                audio_guidance_input,
                avatar_seed_input,
                chunk_seconds_input,
                partial_len_input,
                run_label_input,
            ],
            outputs=[
                generated_audio_out,
                generated_video_out,
                active_run_dir,
                status_md,
                live_logs_out,
                history_dropdown,
            ],
        )

        save_voice_btn.click(
            fn=on_save_voice,
            inputs=[new_voice_name, new_voice_audio, new_voice_transcript, new_voice_notes],
            outputs=[voice_profile_status, voice_dropdown, delete_voice_dropdown],
        )
        delete_voice_btn.click(
            fn=on_delete_voice,
            inputs=delete_voice_dropdown,
            outputs=[voice_profile_status, voice_dropdown, delete_voice_dropdown],
        )

        save_avatar_btn.click(
            fn=on_save_avatar,
            inputs=[new_avatar_name, new_avatar_image, new_avatar_notes],
            outputs=[avatar_profile_status, avatar_dropdown, delete_avatar_dropdown],
        )
        delete_avatar_btn.click(
            fn=on_delete_avatar,
            inputs=delete_avatar_dropdown,
            outputs=[avatar_profile_status, avatar_dropdown, delete_avatar_dropdown],
        )

        history_dropdown.change(
            fn=on_load_history,
            inputs=history_dropdown,
            outputs=[history_video, history_audio, history_script, history_metadata],
        )
        refresh_history_btn.click(
            fn=lambda: (
                gr.update(choices=history_choices()),
                _format_readiness_banner(ws),
            ),
            outputs=[history_dropdown, readiness_md],
        )

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch the local Digital Twin Studio Gradio UI.")
    parser.add_argument(
        "--host", default="0.0.0.0", help="Host interface to bind (default: 0.0.0.0)"
    )
    parser.add_argument("--port", type=int, default=7860, help="Port to serve (default: 7860)")
    parser.add_argument("--root", type=Path, default=None, help="Workspace root override.")
    args = parser.parse_args(argv)

    app = create_app(WorkspacePaths.discover(args.root))
    app.queue()
    app.launch(server_name=args.host, server_port=args.port, share=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
