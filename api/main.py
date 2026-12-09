"""HTTP API: POST an image, get the plates back.

    uvicorn api.main:app --port 8000          # docs: http://localhost:8000/docs

Set ANPR_BACKEND=onnx to serve the ONNX models (run `python -m scripts.export` first).
"""
from __future__ import annotations

import io
import os
from functools import lru_cache

import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

WEIGHTS = {
    "pytorch": ("models/plate_detection.pt", "models/plate_reading.pt"),
    "onnx": ("models/plate_detection.onnx", "models/plate_reading.onnx"),
}
MAX_BYTES = 10 * 1024 * 1024

app = FastAPI(title="Plaka Tanıma API", version="1.0")


class PlateOut(BaseModel):
    text: str
    box: tuple[int, int, int, int]
    confidence: float


class PredictOut(BaseModel):
    plates: list[PlateOut]
    ms: float
    backend: str


def backend_name() -> str:
    name = os.environ.get("ANPR_BACKEND", "pytorch")
    if name not in WEIGHTS:
        raise RuntimeError(f"ANPR_BACKEND must be one of {sorted(WEIGHTS)}")
    return name


@lru_cache(maxsize=1)
def get_reader():
    from anpr.pipeline import PlateReader

    return PlateReader(*WEIGHTS[backend_name()])


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "backend": backend_name()}


@app.post("/predict", response_model=PredictOut)
async def predict(file: UploadFile = File(...), reader=Depends(get_reader)) -> PredictOut:
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB")
    try:
        image = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Not a readable image") from None
    r = reader(image)
    return PredictOut(plates=[PlateOut(text=p.text, box=p.box, confidence=round(p.conf, 4)) for p in r.plates],
                      ms=round(r.ms, 1), backend=backend_name())
