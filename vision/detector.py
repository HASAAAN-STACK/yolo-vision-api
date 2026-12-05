"""YOLOv8 object detector wrapper: load once, detect, filter, annotate."""

from __future__ import annotations

import io
import os
import time
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@lru_cache
def load_model(weights: str | None = None):
    from ultralytics import YOLO

    return YOLO(weights or os.getenv("YOLO_WEIGHTS", "yolov8n.pt"))


def detect(image: Image.Image, conf: float = 0.25, classes: list[str] | None = None) -> tuple[list[Detection], float]:
    """Run detection. Returns detections and inference time in milliseconds."""
    model = load_model()
    t0 = time.perf_counter()
    result = model.predict(np.array(image.convert("RGB")), conf=conf, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    names = result.names
    out = []
    for xyxy, c, k in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
        label = names[int(k)]
        if classes and label not in classes:
            continue
        out.append(Detection(label=label, confidence=round(float(c), 4), box=tuple(round(v, 1) for v in xyxy)))
    out.sort(key=lambda d: d.confidence, reverse=True)
    return out, ms


def summarize(dets: list[Detection]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for d in dets:
        counts[d.label] = counts.get(d.label, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def annotate(image: Image.Image, dets: list[Detection]) -> Image.Image:
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    for d in dets:
        x1, y1, x2, y2 = d.box
        draw.rectangle([x1, y1, x2, y2], outline=(255, 64, 64), width=3)
        tag = f"{d.label} {d.confidence:.2f}"
        draw.rectangle([x1, max(0, y1 - 16), x1 + 7 * len(tag), y1], fill=(255, 64, 64))
        draw.text((x1 + 2, max(0, y1 - 15)), tag, fill=(255, 255, 255))
    return img


def to_dicts(dets: list[Detection]) -> list[dict]:
    return [asdict(d) for d in dets]


def load_image(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))
