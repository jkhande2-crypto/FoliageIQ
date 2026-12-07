"""FastAPI app: thin wrapper over InferenceService (CLAUDE.md §8). No
preprocessing or model-loading logic lives here - it all belongs to
Phase 10's shared service, reused by the Phase 12 Streamlit UI too."""

from __future__ import annotations

import base64
import io
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from plantcare.inference.service import InferenceService

ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT = ROOT / "artifacts" / "models" / "efficientnet_b0_best.pt"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png"}
GRADCAM_DISCLAIMER = (
    "Heatmap shows image regions that influenced this prediction. "
    "It is not proof of disease and does not establish biological causation."
)

app = FastAPI(title="PlantCare AI API")


@lru_cache(maxsize=1)
def _load_service() -> InferenceService:
    return InferenceService(CHECKPOINT)


def get_service() -> InferenceService:
    return _load_service()


async def _load_image(file: UploadFile) -> Image.Image:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(400, f"Unsupported content type '{file.content_type}'. Use JPEG or PNG.")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, f"File too large ({len(data)} bytes); max {MAX_UPLOAD_BYTES}.")
    try:
        return Image.open(io.BytesIO(data))
    except UnidentifiedImageError as exc:
        raise HTTPException(400, "Could not decode image file.") from exc


def _heatmap_to_base64_png(heatmap) -> str:
    image = Image.fromarray((heatmap * 255).astype("uint8"), mode="L")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/classes")
def classes(service: InferenceService = Depends(get_service)) -> dict:
    return {"classes": service.class_names, "count": len(service.class_names)}


@app.post("/predict")
async def predict(file: UploadFile = File(...), service: InferenceService = Depends(get_service)) -> dict:
    image = await _load_image(file)
    return service.predict(image)


@app.post("/explain")
async def explain(file: UploadFile = File(...), service: InferenceService = Depends(get_service)) -> dict:
    image = await _load_image(file)
    result = service.explain(image)
    return {
        "predicted_class": result["predicted_class"],
        "confidence": result["confidence"],
        "heatmap_png_base64": _heatmap_to_base64_png(result["heatmap"]),
        "disclaimer": GRADCAM_DISCLAIMER,
    }
