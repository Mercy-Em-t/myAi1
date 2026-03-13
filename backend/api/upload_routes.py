"""Upload routes — POST /upload/images."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from backend.services.dataset_manager import save_uploaded_images

router = APIRouter()

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/gif",
}


@router.post("/images")
async def upload_images(
    user_id: str = Form(..., description="Unique identifier for the user"),
    files: list[UploadFile] = File(..., description="One or more image files"),
) -> JSONResponse:
    """Upload one or more images to the user's dataset directory.

    - **user_id**: unique user identifier (used as the directory name)
    - **files**: image files to upload
    """
    if not user_id.strip():
        raise HTTPException(status_code=422, detail="user_id must not be empty")

    for upload in files:
        if upload.content_type and upload.content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported media type '{upload.content_type}' for file '{upload.filename}'.",
            )

    saved = save_uploaded_images(user_id.strip(), files)
    return JSONResponse(content={"uploaded": saved})
