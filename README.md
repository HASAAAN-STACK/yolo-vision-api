# 🎯 YOLOv8 Vision API: Real-Time Object Detection as a Service

A production-ready computer vision service. A **YOLOv8** detector is exposed as a **FastAPI** REST API (JSON boxes or an annotated image), with a **Gradio** web demo, a **Docker** image and **CI** that runs real detections on every push. It runs on CPU, with no GPU and no API keys.

## Features
- Detects 80 COCO classes (people, vehicles, animals, everyday objects)
- `POST /detect`: JSON with boxes, confidences, per-class counts and inference time
- `POST /detect/image`: returns the image with boxes drawn
- Confidence threshold and class filtering (`?classes=person,car`)
- Input validation: 10 MB limit and clear errors for non-images
- Model loaded once at startup and cached
- Gradio UI with a live confidence slider

## Architecture

```
client ──HTTP──► FastAPI (api.py) ──► vision/detector.py ──► YOLOv8n (ultralytics, PyTorch CPU)
                                           │
Gradio UI (demo.py) ───────────────────────┘     → boxes, counts, annotated image
```

## Run

```bash
pip install -r requirements.txt
uvicorn api:app --port 8000     # API + docs at http://localhost:8000/docs
python demo.py                  # web demo at http://localhost:7860
python -m pytest -q -s          # tests on a real image
```

Docker:

```bash
docker build -t vision-api . && docker run -p 8000:8000 vision-api
curl -F "file=@photo.jpg" "localhost:8000/detect?conf=0.3"
```

## Example response

```json
{
  "width": 810, "height": 1080, "inference_ms": 85.2,
  "counts": {"person": 4, "bus": 1},
  "detections": [{"label": "bus", "confidence": 0.87, "box": [17.1, 230.4, 801.5, 768.9]}]
}
```

Swap in a larger or custom-trained model with `YOLO_WEIGHTS=yolov8s.pt`, or point it at your own fine-tuned weights.
