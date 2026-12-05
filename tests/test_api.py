"""End-to-end tests: real YOLOv8n weights on the sample image bundled with ultralytics."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from ultralytics.utils import ASSETS

from api import app

BUS = Path(ASSETS) / "bus.jpg"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "classes": 80}


def test_detects_people_and_bus(client):
    with open(BUS, "rb") as f:
        r = client.post("/detect", files={"file": ("bus.jpg", f, "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    print("counts:", body["counts"], "inference_ms:", body["inference_ms"])
    assert body["counts"].get("person", 0) >= 3
    assert body["counts"].get("bus", 0) >= 1
    assert all(0 <= d["confidence"] <= 1 for d in body["detections"])


def test_class_filter(client):
    with open(BUS, "rb") as f:
        r = client.post("/detect?classes=bus", files={"file": ("bus.jpg", f, "image/jpeg")})
    assert set(r.json()["counts"]) == {"bus"}


def test_annotated_image(client):
    with open(BUS, "rb") as f:
        r = client.post("/detect/image", files={"file": ("bus.jpg", f, "image/jpeg")})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert len(r.content) > 10_000


def test_rejects_non_image(client):
    r = client.post("/detect", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 400
