"""Local storage and management for reusable voice and avatar profiles."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from digital_twin.config import WorkspacePaths
from digital_twin.validation import (
    ValidationResult,
    normalize_audio_to_wav,
    validate_avatar_photo,
    validate_voice_sample,
)

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def slugify(name: str) -> str:
    """Convert a human-readable profile name into a filesystem-safe slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip().lower()).strip("-")
    if not cleaned:
        raise ValueError("Profile name must contain at least one alphanumeric character.")
    return cleaned[:64]


@dataclass(frozen=True)
class VoiceProfile:
    """Saved local reference voice sample and optional transcript."""

    name: str
    slug: str
    audio_path: Path
    transcript: str = ""
    notes: str = ""
    created_at: str = ""

    def to_metadata(self) -> dict[str, str]:
        data = asdict(self)
        data["audio_filename"] = self.audio_path.name
        data.pop("audio_path", None)
        return data


@dataclass(frozen=True)
class AvatarProfile:
    """Saved local reference portrait photo for avatar animation."""

    name: str
    slug: str
    image_path: Path
    notes: str = ""
    created_at: str = ""

    def to_metadata(self) -> dict[str, str]:
        data = asdict(self)
        data["image_filename"] = self.image_path.name
        data.pop("image_path", None)
        return data


class ProfileStore:
    """File-backed store for voice and avatar profiles under data/profiles/."""

    def __init__(self, paths: WorkspacePaths) -> None:
        self.paths = paths
        self.paths.voices_dir.mkdir(parents=True, exist_ok=True)
        self.paths.avatars_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------- Voice Profiles -------------------------

    def save_voice_profile_with_validation(
        self,
        name: str,
        audio_source: Path | str,
        transcript: str = "",
        notes: str = "",
        *,
        normalize_wav: bool = True,
    ) -> tuple[VoiceProfile, ValidationResult]:
        src = Path(audio_source).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {src}")
        ext = src.suffix.lower() or ".wav"
        if ext not in ALLOWED_AUDIO_EXTENSIONS:
            raise ValueError(
                f"Unsupported audio format '{ext}'. Supported: {sorted(ALLOWED_AUDIO_EXTENSIONS)}"
            )

        slug = slugify(name)
        profile_dir = self.paths.voices_dir / slug
        profile_dir.mkdir(parents=True, exist_ok=True)

        # Clean up any prior reference audio files with different extensions
        for existing in profile_dir.glob("reference.*"):
            existing.unlink(missing_ok=True)

        if normalize_wav:
            dest_audio = profile_dir / "reference.wav"
            normalize_audio_to_wav(src, dest_audio)
        else:
            dest_audio = profile_dir / f"reference{ext}"
            shutil.copy2(src, dest_audio)

        validation = validate_voice_sample(dest_audio)
        if not validation.ok:
            dest_audio.unlink(missing_ok=True)
            raise ValueError("; ".join(validation.errors))

        profile = VoiceProfile(
            name=name.strip(),
            slug=slug,
            audio_path=dest_audio,
            transcript=transcript.strip(),
            notes=notes.strip(),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        metadata = profile.to_metadata()
        (profile_dir / "profile.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        return profile, validation

    def save_voice_profile(
        self,
        name: str,
        audio_source: Path | str,
        transcript: str = "",
        notes: str = "",
        *,
        normalize_wav: bool = True,
    ) -> VoiceProfile:
        profile, _validation = self.save_voice_profile_with_validation(
            name=name,
            audio_source=audio_source,
            transcript=transcript,
            notes=notes,
            normalize_wav=normalize_wav,
        )
        return profile

    def get_voice_profile(self, slug_or_name: str) -> VoiceProfile:
        slug = slugify(slug_or_name)
        profile_dir = self.paths.voices_dir / slug
        meta_path = profile_dir / "profile.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Voice profile '{slug_or_name}' not found.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        audio_path = profile_dir / meta["audio_filename"]
        return VoiceProfile(
            name=meta["name"],
            slug=meta["slug"],
            audio_path=audio_path,
            transcript=meta.get("transcript", ""),
            notes=meta.get("notes", ""),
            created_at=meta.get("created_at", ""),
        )

    def list_voice_profiles(self) -> list[VoiceProfile]:
        profiles: list[VoiceProfile] = []
        if not self.paths.voices_dir.is_dir():
            return profiles
        for meta_path in sorted(self.paths.voices_dir.glob("*/profile.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                audio_path = meta_path.parent / meta["audio_filename"]
                if audio_path.is_file():
                    profiles.append(
                        VoiceProfile(
                            name=meta["name"],
                            slug=meta["slug"],
                            audio_path=audio_path,
                            transcript=meta.get("transcript", ""),
                            notes=meta.get("notes", ""),
                            created_at=meta.get("created_at", ""),
                        )
                    )
            except (KeyError, json.JSONDecodeError):
                continue
        return profiles

    def delete_voice_profile(self, slug_or_name: str) -> bool:
        slug = slugify(slug_or_name)
        profile_dir = self.paths.voices_dir / slug
        if not profile_dir.is_dir():
            return False
        shutil.rmtree(profile_dir)
        return True

    # ------------------------- Avatar Profiles -------------------------

    def save_avatar_profile_with_validation(
        self,
        name: str,
        image_source: Path | str,
        notes: str = "",
    ) -> tuple[AvatarProfile, ValidationResult]:
        src = Path(image_source).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Avatar image file not found: {src}")
        ext = src.suffix.lower() or ".png"
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            raise ValueError(
                f"Unsupported image format '{ext}'. Supported: {sorted(ALLOWED_IMAGE_EXTENSIONS)}"
            )

        validation = validate_avatar_photo(src)
        if not validation.ok:
            raise ValueError("; ".join(validation.errors))

        slug = slugify(name)
        profile_dir = self.paths.avatars_dir / slug
        profile_dir.mkdir(parents=True, exist_ok=True)

        for existing in profile_dir.glob("portrait.*"):
            existing.unlink(missing_ok=True)

        dest_image = profile_dir / f"portrait{ext}"
        shutil.copy2(src, dest_image)

        profile = AvatarProfile(
            name=name.strip(),
            slug=slug,
            image_path=dest_image,
            notes=notes.strip(),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        (profile_dir / "profile.json").write_text(
            json.dumps(profile.to_metadata(), indent=2),
            encoding="utf-8",
        )
        return profile, validation

    def save_avatar_profile(
        self,
        name: str,
        image_source: Path | str,
        notes: str = "",
    ) -> AvatarProfile:
        profile, _validation = self.save_avatar_profile_with_validation(
            name=name,
            image_source=image_source,
            notes=notes,
        )
        return profile

    def get_avatar_profile(self, slug_or_name: str) -> AvatarProfile:
        slug = slugify(slug_or_name)
        profile_dir = self.paths.avatars_dir / slug
        meta_path = profile_dir / "profile.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Avatar profile '{slug_or_name}' not found.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        image_path = profile_dir / meta["image_filename"]
        return AvatarProfile(
            name=meta["name"],
            slug=meta["slug"],
            image_path=image_path,
            notes=meta.get("notes", ""),
            created_at=meta.get("created_at", ""),
        )

    def list_avatar_profiles(self) -> list[AvatarProfile]:
        profiles: list[AvatarProfile] = []
        if not self.paths.avatars_dir.is_dir():
            return profiles
        for meta_path in sorted(self.paths.avatars_dir.glob("*/profile.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                image_path = meta_path.parent / meta["image_filename"]
                if image_path.is_file():
                    profiles.append(
                        AvatarProfile(
                            name=meta["name"],
                            slug=meta["slug"],
                            image_path=image_path,
                            notes=meta.get("notes", ""),
                            created_at=meta.get("created_at", ""),
                        )
                    )
            except (KeyError, json.JSONDecodeError):
                continue
        return profiles

    def delete_avatar_profile(self, slug_or_name: str) -> bool:
        slug = slugify(slug_or_name)
        profile_dir = self.paths.avatars_dir / slug
        if not profile_dir.is_dir():
            return False
        shutil.rmtree(profile_dir)
        return True
