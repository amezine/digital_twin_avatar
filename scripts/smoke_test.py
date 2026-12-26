"""Container and GPU smoke test for Digital Twin Studio (NVIDIA CUDA & AMD ROCm).

Verifies:
1. CLI binaries (ffmpeg, uv, ruff, agy)
2. Python package imports & PyTorch/Transformers/Diffusers/VoxCPM ABI versions
3. GPU availability and basic tensor execution (CUDA or ROCm)
4. Model & EchoMimicV3 readiness
5. Optional end-to-end render test (--run-render) when models and sample assets are provided
"""

from __future__ import annotations

import argparse
import importlib
import shutil
import sys
from pathlib import Path

from digital_twin.config import WorkspacePaths, detect_gpu_info

REQUIRED_BINARIES = ("ffmpeg", "uv", "ruff")
OPTIONAL_BINARIES = ("agy",)
REQUIRED_MODULES = (
    "torch",
    "torchvision",
    "torchaudio",
    "voxcpm",
    "diffusers",
    "transformers",
    "accelerate",
    "safetensors",
    "gradio",
    "cv2",
    "soundfile",
    "librosa",
    "moviepy",
    "omegaconf",
    "digital_twin",
)


def check_binaries() -> tuple[list[str], list[str]]:
    missing_req = [name for name in REQUIRED_BINARIES if shutil.which(name) is None]
    missing_opt = [name for name in OPTIONAL_BINARIES if shutil.which(name) is None]
    return missing_req, missing_opt


def check_imports() -> tuple[dict[str, str], list[str]]:
    versions: dict[str, str] = {}
    failures: list[str] = []
    for mod_name in REQUIRED_MODULES:
        try:
            mod = importlib.import_module(mod_name)
            versions[mod_name] = str(getattr(mod, "__version__", "installed"))
        except Exception as exc:
            failures.append(f"{mod_name}: {exc}")
    return versions, failures


def check_gpu_tensor_op(allow_cpu: bool = False) -> tuple[bool, str]:
    gpu = detect_gpu_info()
    if not gpu.is_gpu:
        if allow_cpu:
            return True, f"SKIPPED GPU matmul (--allow-cpu): {gpu.summary()}"
        return False, f"No GPU detected: {gpu.summary()}"

    import torch

    x = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
    y = x @ x.T
    torch.cuda.synchronize()
    val = float(y[0, 0].item())
    return True, f"OK ({gpu.summary()}, matmul[0,0]={val:.3f})"


def run_smoke_test(
    *,
    root: Path | None = None,
    allow_cpu: bool = False,
    require_models: bool = False,
    run_render: bool = False,
    voice_profile: str | None = None,
    avatar_profile: str | None = None,
    mode: str = "flash",
) -> int:
    paths = WorkspacePaths.discover(root)
    failed = False

    print("=== 1. System Binaries ===")
    missing_req, missing_opt = check_binaries()
    for b in REQUIRED_BINARIES:
        status = "OK" if b not in missing_req else "MISSING"
        print(f"  [{status}] {b}")
    for b in OPTIONAL_BINARIES:
        status = "OK" if b not in missing_opt else "NOT ON PATH"
        print(f"  [{status}] {b}")
    if missing_req:
        failed = True

    print("\n=== 2. Python Imports & Versions ===")
    versions, import_failures = check_imports()
    for mod, ver in versions.items():
        print(f"  [OK] {mod}=={ver}")
    for err in import_failures:
        print(f"  [FAIL] {err}")
        failed = True

    print("\n=== 3. GPU Compute Check ===")
    gpu_ok, gpu_msg = check_gpu_tensor_op(allow_cpu=allow_cpu)
    print(f"  [{'OK' if gpu_ok else 'FAIL'}] {gpu_msg}")
    if not gpu_ok:
        failed = True

    print("\n=== 4. Model & EchoMimicV3 Readiness ===")
    report = paths.readiness_report()
    for key, ok in report.items():
        print(f"  [{'READY' if ok else 'MISSING'}] {key}")
    if require_models and not all(
        report[k] for k in ("voxcpm2", "echomimic_repo", "wan_base", f"echomimic_{mode}")
    ):
        print(f"  [FAIL] Required assets for --mode {mode} are missing.")
        failed = True

    if run_render:
        print("\n=== 5. End-to-End Render Smoke Test ===")
        if not voice_profile or not avatar_profile:
            print("  [FAIL] --run-render requires --voice and --avatar profile slugs.")
            return 1
        from digital_twin.pipeline import DigitalTwinPipeline

        pipeline = DigitalTwinPipeline(paths)
        run_dir, audio_path, video_path, meta = pipeline.generate_full_video(
            text="Hello! This is a quick local smoke test of our digital twin pipeline.",
            voice_profile=voice_profile,
            avatar_profile=avatar_profile,
            avatar_mode=mode,  # type: ignore[arg-type]
            resolution=512,
            run_label="smoke-test",
        )
        print(f"  [OK] Rendered {meta.audio_duration_seconds}s audio -> {audio_path}")
        print(f"  [OK] Rendered video -> {video_path} (run dir: {run_dir})")

    print(f"\nSmoke test result: {'FAILED' if failed else 'PASSED'}")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify container toolchain, GPU compute, and optional end-to-end render."
    )
    parser.add_argument("--root", type=Path, default=None, help="Workspace root override.")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Do not fail when running on a CPU-only machine.",
    )
    parser.add_argument(
        "--require-models",
        action="store_true",
        help="Fail if VoxCPM2 / EchoMimicV3 checkpoints are not yet downloaded.",
    )
    parser.add_argument(
        "--run-render",
        action="store_true",
        help="Execute a short end-to-end VoxCPM2 + EchoMimicV3 render using saved profiles.",
    )
    parser.add_argument("--voice", type=str, default=None, help="Saved voice profile for render.")
    parser.add_argument("--avatar", type=str, default=None, help="Saved avatar profile for render.")
    parser.add_argument("--mode", choices=["flash", "preview"], default="flash")
    args = parser.parse_args(argv)
    return run_smoke_test(
        root=args.root,
        allow_cpu=args.allow_cpu,
        require_models=args.require_models,
        run_render=args.run_render,
        voice_profile=args.voice,
        avatar_profile=args.avatar,
        mode=args.mode,
    )


if __name__ == "__main__":
    sys.exit(main())
