"""REST API for real-time object detection.

Run:  uvicorn api:app --port 8000      Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import io

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse

from vision.detector import annotate, detect, load_image, load_model, summarize, to_dicts

app = FastAPI(title="YOLOv8 Vision API", version="1.0.0",
              description="Detect 80 kinds of objects in images. Returns JSON boxes or an annotated image.")

MAX_BYTES = 10 * 1024 * 1024


async def _read(file: UploadFile):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image larger than 10 MB")
    try:
        return load_image(data)
    except Exception:
        raise HTTPException(400, "File is not a valid image")


@app.on_event("startup")
def warm_up():
    load_model()


@app.get("/health")
def health():
    return {"status": "ok", "classes": len(load_model().names)}


@app.post("/detect")
async def detect_json(file: UploadFile = File(...), conf: float = Query(0.25, ge=0.05, le=0.95),
                      classes: str | None = Query(None, description="Comma-separated labels to keep, e.g. person,car")):
    img = await _read(file)
    keep = [c.strip() for c in classes.split(",")] if classes else None
    dets, ms = detect(img, conf=conf, classes=keep)
    return {"width": img.width, "height": img.height, "inference_ms": round(ms, 1),
            "counts": summarize(dets), "detections": to_dicts(dets)}


@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...), conf: float = Query(0.25, ge=0.05, le=0.95)):
    img = await _read(file)
    dets, _ = detect(img, conf=conf)
    buf = io.BytesIO()
    annotate(img, dets).save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/jpeg")
