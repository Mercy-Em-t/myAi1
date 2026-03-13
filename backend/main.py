"""AI Self — FastAPI backend service (MVP).

Start the server:
    uvicorn backend.main:app --reload

Or from inside the backend/ directory:
    uvicorn main:app --reload
"""

from __future__ import annotations

from fastapi import FastAPI

from backend.api.generate_routes import router as generate_router
from backend.api.upload_routes import router as upload_router

app = FastAPI(
    title="AI Self Backend",
    description=(
        "MVP backend for the AI Self platform. "
        "Supports dataset image uploads and AI image generation via Stable Diffusion."
    ),
    version="0.1.0",
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(upload_router, prefix="/upload", tags=["upload"])
app.include_router(generate_router, prefix="/generate", tags=["generate"])


@app.get("/", tags=["health"])
async def root():
    """Health-check endpoint."""
    return {"status": "ok", "message": "AI Self backend is running"}
