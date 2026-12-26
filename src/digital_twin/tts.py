"""Local voice cloning and speech synthesis engine powered by VoxCPM2 (Apache 2.0)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from digital_twin.config import (
    VOXCPM2_HF_REPO,
    VoiceCloningMode,
    WorkspacePaths,
    detect_gpu_info,
    release_gpu_memory,
)


@dataclass(frozen=True)
class TTSRequest:
    """Parameters for a single local VoxCPM2 voice-cloning generation."""

    text: str
    reference_audio: Path
    reference_transcript: str = ""
    style_prompt: str = ""
    cloning_mode: VoiceCloningMode = "auto"
    cfg_value: float = 2.0
    inference_timesteps: int = 10
    seed: int = 42
    normalize: bool = False
    optimize: bool | None = None


def resolve_cloning_mode(request: TTSRequest) -> str:
    """Resolve 'auto' cloning mode into VoxCPM2's concrete strategy."""
    if request.cloning_mode == "controllable":
        return "controllable"
    if request.cloning_mode == "ultimate":
        if not request.reference_transcript.strip():
            raise ValueError(
                "Ultimate cloning requires a reference transcript matching the voice clip."
            )
        return "ultimate"
    # Auto: controllable if a style prompt is set, else ultimate if transcript exists
    if request.style_prompt.strip():
        return "controllable"
    if request.reference_transcript.strip():
        return "ultimate"
    return "reference"


def build_voxcpm2_kwargs(request: TTSRequest) -> dict[str, Any]:
    """Build validated keyword arguments for VoxCPM.generate()."""
    clean_text = " ".join(request.text.strip().split())
    if not clean_text:
        raise ValueError("Presentation script text must not be empty.")

    ref_audio = Path(request.reference_audio)
    if not ref_audio.is_file():
        raise FileNotFoundError(f"Reference audio file does not exist: {ref_audio}")

    strategy = resolve_cloning_mode(request)
    style = request.style_prompt.strip()
    transcript = request.reference_transcript.strip()

    kwargs: dict[str, Any] = {
        "cfg_value": float(request.cfg_value),
        "inference_timesteps": int(request.inference_timesteps),
        "normalize": bool(request.normalize),
        "denoise": False,
        "seed": int(request.seed),
    }

    if strategy == "controllable":
        kwargs["text"] = f"({style}){clean_text}" if style else clean_text
        kwargs["reference_wav_path"] = str(ref_audio)
    elif strategy == "ultimate":
        kwargs["text"] = clean_text
        kwargs["prompt_wav_path"] = str(ref_audio)
        kwargs["prompt_text"] = transcript
        kwargs["reference_wav_path"] = str(ref_audio)
    else:
        kwargs["text"] = clean_text
        kwargs["reference_wav_path"] = str(ref_audio)

    return kwargs


class VoxCPM2Engine:
    """Runs VoxCPM2 locally and explicitly frees GPU VRAM after synthesis."""

    def __init__(self, paths: WorkspacePaths) -> None:
        self.paths = paths

    def _model_source(self) -> str:
        if (self.paths.voxcpm2_dir / "config.json").is_file():
            return str(self.paths.voxcpm2_dir)
        return VOXCPM2_HF_REPO

    def synthesize(
        self,
        request: TTSRequest,
        output_wav_path: Path | str,
        *,
        unload_after: bool = True,
    ) -> tuple[Path, int, str]:
        """Generate a 48 kHz WAV file with the cloned voice.

        Returns:
            (output_path, sample_rate, resolved_strategy)
        """
        import soundfile as sf
        from voxcpm import VoxCPM

        kwargs = build_voxcpm2_kwargs(request)
        strategy = resolve_cloning_mode(request)
        output_path = Path(output_wav_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        gpu_info = detect_gpu_info()
        # Default torch.compile off on ROCm/CPU for maximum portability; allow explicit override
        use_optimize = request.optimize if request.optimize is not None else False
        device = "cuda" if gpu_info.is_gpu else "cpu"

        model = None
        try:
            model = VoxCPM.from_pretrained(
                self._model_source(),
                load_denoiser=False,
                optimize=use_optimize,
                device=device,
            )
            wav = model.generate(**kwargs)
            sample_rate = int(getattr(model.tts_model, "sample_rate", 48000))
            sf.write(str(output_path), wav, sample_rate)
            return output_path, sample_rate, strategy
        finally:
            if unload_after:
                del model
                release_gpu_memory()
