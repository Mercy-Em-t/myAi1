"""Dataset manager: handles saving user-uploaded images to the local filesystem."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import UploadFile

# Root directory where per-user datasets are stored (relative to the repo root).
DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "users"


def get_user_image_dir(user_id: str) -> Path:
    """Return (and create) the image directory for *user_id*."""
    image_dir = DATA_ROOT / user_id / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    return image_dir


def save_uploaded_images(user_id: str, files: list[UploadFile]) -> list[str]:
    """Persist *files* to the user's image directory.

    Returns the list of saved filenames.
    """
    image_dir = get_user_image_dir(user_id)
    saved: list[str] = []

    for upload in files:
        filename = Path(upload.filename).name  # strip any directory component
        dest = image_dir / filename
        with dest.open("wb") as out:
            shutil.copyfileobj(upload.file, out)
        saved.append(filename)

    return saved
