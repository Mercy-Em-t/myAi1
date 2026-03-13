"""Generate routes — POST /generate/image."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from backend.services.image_generator import generate_image

router = APIRouter()


class GenerateRequest(BaseModel):
    user_id: str = Field(..., description="Unique identifier for the user")
    prompt: str = Field(..., description="Text prompt for image generation")
    negative_prompt: str | None = Field(
        default=None, description="Optional text describing what to avoid in the image"
    )
    num_inference_steps: int = Field(
        default=50, ge=1, le=150, description="Number of denoising steps (1–150)"
    )
    guidance_scale: float = Field(
        default=7.5, ge=1.0, le=20.0, description="Classifier-free guidance scale (1–20)"
    )


@router.post("/image")
async def generate_image_endpoint(request: GenerateRequest) -> JSONResponse:
    """Generate an image from a text prompt using Stable Diffusion.

    - **user_id**: unique user identifier (reserved for future per-user tracking)
    - **prompt**: text description of the desired image
    - **negative_prompt**: optional description of what to avoid
    - **num_inference_steps**: denoising steps (higher = better quality, slower)
    - **guidance_scale**: how closely the image follows the prompt
    """
    if not request.user_id.strip():
        raise HTTPException(status_code=422, detail="user_id must not be empty")
    if not request.prompt.strip():
        raise HTTPException(status_code=422, detail="prompt must not be empty")

    image_path = generate_image(
        prompt=request.prompt.strip(),
        negative_prompt=request.negative_prompt,
        num_inference_steps=request.num_inference_steps,
        guidance_scale=request.guidance_scale,
    )
    return JSONResponse(content={"image": image_path})
