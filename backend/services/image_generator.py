"""Image generator service using Stable Diffusion via HuggingFace Diffusers.

The pipeline is loaded **once** at module import time and reused across all
requests to avoid the significant per-request overhead of loading the model.
"""

from __future__ import annotations

import uuid
from pathlib import Path

# ---------------------------------------------------------------------------
# Output directory (relative to the repo root)
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "images"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
MODEL_ID = "runwayml/stable-diffusion-v1-5"

# ---------------------------------------------------------------------------
# Lazy pipeline loader
# The pipeline is initialised on the first call to `generate_image` so that
# importing this module does not immediately download / load the model (which
# would slow down test runs and app start-up when the model is not needed).
# ---------------------------------------------------------------------------
_pipeline = None


def _load_pipeline():
    """Load the Stable Diffusion pipeline (CPU / CUDA / MPS)."""
    import torch
    from diffusers import StableDiffusionPipeline

    global _pipeline  # noqa: PLW0603

    device = "cpu"
    torch_dtype = torch.float32

    if torch.cuda.is_available():
        device = "cuda"
        torch_dtype = torch.float16
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
        torch_dtype = torch.float16

    _pipeline = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch_dtype,
    ).to(device)

    # Reduce memory footprint when running on GPU
    if device in ("cuda", "mps"):
        _pipeline.enable_attention_slicing()

    return _pipeline


def get_pipeline():
    """Return the (possibly cached) pipeline, loading it on first call."""
    global _pipeline  # noqa: PLW0603
    if _pipeline is None:
        _pipeline = _load_pipeline()
    return _pipeline


def generate_image(
    prompt: str,
    negative_prompt: str | None = None,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
) -> str:
    """Generate an image from *prompt* using Stable Diffusion.

    Args:
        prompt: Text description of the desired image.
        negative_prompt: Optional text describing what to avoid in the image.
        num_inference_steps: Number of denoising steps (higher = better quality,
            slower inference). Defaults to 50.
        guidance_scale: Classifier-free guidance scale. Higher values produce
            images that more closely follow the prompt. Defaults to 7.5.

    Returns:
        Path to the saved PNG file (relative to the repo root).
    """
    pipeline = get_pipeline()
    result = pipeline(
        prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
    )
    image = result.images[0]

    filename = f"generated_{uuid.uuid4().hex}.png"
    output_path = OUTPUT_DIR / filename
    image.save(str(output_path))

    # Return a portable, forward-slash path for the response JSON
    return f"outputs/images/{filename}"
