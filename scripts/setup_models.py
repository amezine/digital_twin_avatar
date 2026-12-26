"""Bootstrap upstream EchoMimicV3 code and Hugging Face model weights locally."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from digital_twin.config import (
    ECHOMIMIC_GIT_URL,
    ECHOMIMIC_HF_REPO,
    FLASH_WAV2VEC_HF_REPO,
    PREVIEW_WAV2VEC_HF_REPO,
    VOXCPM2_HF_REPO,
    WAN_BASE_HF_REPO,
    WorkspacePaths,
)


def clone_or_update_echomimic(paths: WorkspacePaths) -> None:
    if (paths.echomimic_dir / ".git").is_dir():
        print(f"[ok] EchoMimicV3 repo already present at {paths.echomimic_dir}")
        return
    paths.third_party_dir.mkdir(parents=True, exist_ok=True)
    print(f"[clone] Cloning {ECHOMIMIC_GIT_URL} -> {paths.echomimic_dir}")
    subprocess.run(
        ["git", "clone", "--depth", "1", ECHOMIMIC_GIT_URL, str(paths.echomimic_dir)],
        check=True,
    )


def download_hf_repo(
    repo_id: str,
    local_dir: Path,
    *,
    allow_patterns: list[str] | None = None,
) -> None:
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] {repo_id} -> {local_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Clone EchoMimicV3 and download VoxCPM2 + EchoMimicV3 Hugging Face weights."
    )
    parser.add_argument(
        "--mode",
        choices=["flash", "preview", "all"],
        default="flash",
        help="Which EchoMimicV3 checkpoints to download (default: flash).",
    )
    parser.add_argument(
        "--skip-tts",
        action="store_true",
        help="Skip downloading openbmb/VoxCPM2 weights.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Workspace root override.",
    )
    args = parser.parse_args(argv)

    paths = WorkspacePaths.discover(args.root)
    paths.ensure_runtime_dirs()

    clone_or_update_echomimic(paths)

    if not args.skip_tts:
        download_hf_repo(VOXCPM2_HF_REPO, paths.voxcpm2_dir)

    download_hf_repo(WAN_BASE_HF_REPO, paths.wan_base_dir)

    if args.mode in {"flash", "all"}:
        download_hf_repo(
            ECHOMIMIC_HF_REPO,
            paths.models_dir / "EchoMimicV3",
            allow_patterns=["echomimicv3-flash-pro/*"],
        )
        download_hf_repo(FLASH_WAV2VEC_HF_REPO, paths.flash_wav2vec_dir)

    if args.mode in {"preview", "all"}:
        download_hf_repo(
            ECHOMIMIC_HF_REPO,
            paths.models_dir / "EchoMimicV3",
            allow_patterns=["transformer/*"],
        )
        download_hf_repo(PREVIEW_WAV2VEC_HF_REPO, paths.preview_wav2vec_dir)

    print("\nReadiness summary:")
    for key, ok in paths.readiness_report().items():
        status = "READY" if ok else "NOT DOWNLOADED"
        print(f"  - {key}: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
