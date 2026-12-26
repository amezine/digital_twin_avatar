"""Configuration, workspace paths, GPU detection, and VRAM cleanup utilities."""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

AvatarMode = Literal["flash", "preview"]
VoiceCloningMode = Literal["auto", "ultimate", "controllable"]

VOXCPM2_HF_REPO = "openbmb/VoxCPM2"
WAN_BASE_HF_REPO = "alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP"
ECHOMIMIC_HF_REPO = "BadToBest/EchoMimicV3"
FLASH_WAV2VEC_HF_REPO = "TencentGameMate/chinese-wav2vec2-base"
PREVIEW_WAV2VEC_HF_REPO = "facebook/wav2vec2-base-960h"
ECHOMIMIC_GIT_URL = "https://github.com/antgroup/echomimic_v3.git"

DEFAULT_AVATAR_PROMPT = (
    "A person speaking naturally and confidently to the camera "
    "with subtle, expressive hand gestures."
)
DEFAULT_NEGATIVE_PROMPT = (
    "Gesture is bad. Gesture is unclear. Strange and twisted hands. Bad hands. Bad fingers. "
    "Unclear and blurry hands. Blurry face, deformed mouth, flickering, jitter, frame jump."
)


@dataclass(frozen=True)
class GpuInfo:
    """Detected GPU runtime information."""

    backend: Literal["cuda", "rocm", "cpu"]
    device_name: str
    vram_gb: float | None

    @property
    def is_gpu(self) -> bool:
        return self.backend in {"cuda", "rocm"}

    @property
    def is_rocm(self) -> bool:
        return self.backend == "rocm"

    def summary(self) -> str:
        if not self.is_gpu:
            return "CPU only (no CUDA/ROCm GPU detected)"
        vram = f"{self.vram_gb:.1f} GB VRAM" if self.vram_gb is not None else "unknown VRAM"
        label = "AMD ROCm" if self.is_rocm else "NVIDIA CUDA"
        return f"{label} — {self.device_name} ({vram})"


@dataclass(frozen=True)
class WorkspacePaths:
    """Resolved workspace directory layout for profiles, outputs, models, and third-party code."""

    root: Path

    @classmethod
    def discover(cls, root: Path | str | None = None) -> WorkspacePaths:
        if root is not None:
            return cls(Path(root).expanduser().resolve())
        env_root = os.environ.get("DIGITAL_TWIN_ROOT")
        if env_root:
            return cls(Path(env_root).expanduser().resolve())
        # Resolve relative to repository root (src/digital_twin/config.py -> repo root)
        candidate = Path(__file__).resolve().parents[2]
        if (candidate / "pyproject.toml").exists():
            return cls(candidate)
        return cls(Path.cwd().resolve())

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def profiles_dir(self) -> Path:
        return self.data_dir / "profiles"

    @property
    def voices_dir(self) -> Path:
        return self.profiles_dir / "voices"

    @property
    def avatars_dir(self) -> Path:
        return self.profiles_dir / "avatars"

    @property
    def outputs_dir(self) -> Path:
        return self.root / "outputs"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def third_party_dir(self) -> Path:
        return self.root / "third_party"

    @property
    def echomimic_dir(self) -> Path:
        return self.third_party_dir / "echomimic_v3"

    @property
    def scripts_dir(self) -> Path:
        return self.root / "scripts"

    @property
    def voxcpm2_dir(self) -> Path:
        return self.models_dir / "VoxCPM2"

    @property
    def wan_base_dir(self) -> Path:
        return self.models_dir / "Wan2.1-Fun-V1.1-1.3B-InP"

    @property
    def echomimic_flash_transformer(self) -> Path:
        return (
            self.models_dir
            / "EchoMimicV3"
            / "echomimicv3-flash-pro"
            / "transformer"
            / "diffusion_pytorch_model.safetensors"
        )

    @property
    def echomimic_preview_transformer(self) -> Path:
        return (
            self.models_dir / "EchoMimicV3" / "transformer" / "diffusion_pytorch_model.safetensors"
        )

    @property
    def flash_wav2vec_dir(self) -> Path:
        return self.models_dir / "chinese-wav2vec2-base"

    @property
    def preview_wav2vec_dir(self) -> Path:
        return self.models_dir / "wav2vec2-base-960h"

    def ensure_runtime_dirs(self) -> None:
        for directory in (
            self.voices_dir,
            self.avatars_dir,
            self.outputs_dir,
            self.models_dir,
            self.third_party_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def readiness_report(self) -> dict[str, bool]:
        return {
            "voxcpm2": self.voxcpm2_dir.is_dir() and (self.voxcpm2_dir / "config.json").is_file(),
            "echomimic_repo": (self.echomimic_dir / "infer_flash.py").is_file(),
            "wan_base": self.wan_base_dir.is_dir(),
            "echomimic_flash": (
                self.echomimic_flash_transformer.is_file() and self.flash_wav2vec_dir.is_dir()
            ),
            "echomimic_preview": (
                self.echomimic_preview_transformer.is_file() and self.preview_wav2vec_dir.is_dir()
            ),
        }


def detect_gpu_info() -> GpuInfo:
    """Detect CUDA or ROCm GPU availability without crashing if torch is absent."""
    try:
        import torch
    except ImportError:
        return GpuInfo(backend="cpu", device_name="PyTorch not installed", vram_gb=None)

    if not torch.cuda.is_available():
        return GpuInfo(backend="cpu", device_name="CPU", vram_gb=None)

    is_rocm = getattr(torch.version, "hip", None) is not None
    device_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    return GpuInfo(
        backend="rocm" if is_rocm else "cuda",
        device_name=device_name,
        vram_gb=vram_gb,
    )


def release_gpu_memory() -> None:
    """Release Python objects and cached GPU memory between pipeline stages."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except ImportError:
        pass
