"""FastAPI service: upload a product photo, get "good" or "defect".

Serves the INT8 ONNX model with ONNX Runtime; the image doesn't need PyTorch.
Run locally:  uvicorn app.main:app --reload     Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import RedirectResponse
from PIL import Image, UnidentifiedImageError

from defect.inference import OnnxDefectClassifier

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", "models/model.int8.onnx"))
    metadata_path = Path(os.getenv("METADATA_PATH", "models/model.json"))
    app.state.classifier = (
        OnnxDefectClassifier(model_path, metadata_path, threads=int(os.getenv("ORT_THREADS", "0")) or None)
        if model_path.exists() and metadata_path.exists()
        else None
    )
    yield


app = FastAPI(
    title="Defect Detection API",
    version="1.0.0",
    lifespan=lifespan,
    description="Upload a product image; get good/defect and a probability.",
)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/docs")


@app.get("/health")
def health(request: Request) -> dict:
    classifier = request.app.state.classifier
    return {
        "status": "ok",
        "model_loaded": classifier is not None,
        "model": classifier.model_path.name if classifier else None,
    }


@app.post("/predict")
async def predict(request: Request, file: Annotated[UploadFile, File()]) -> dict:
    classifier = request.app.state.classifier
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train, export and quantize first (see README).")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image larger than 10 MB")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="The file is not a readable image") from error
    return classifier.predict(image) | {"filename": file.filename}
