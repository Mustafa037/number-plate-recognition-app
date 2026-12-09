import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from anpr.ordering import CharBox
from anpr.pipeline import Plate, Reading
from api.main import app, get_reader

ROOT = Path(__file__).resolve().parents[1]


def png_bytes(w=64, h=48) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 120, 120)).save(buf, format="PNG")
    return buf.getvalue()


class FakeReader:
    def __init__(self):
        self.shapes = []

    def __call__(self, image):
        self.shapes.append(image.shape)
        return Reading([Plate("34ABC123", (1, 2, 30, 12), 0.91234, [CharBox("3", 0, 0, 1, 1)])], 12.34)


@pytest.fixture
def client():
    fake = FakeReader()
    app.dependency_overrides[get_reader] = lambda: fake
    yield TestClient(app), fake
    app.dependency_overrides.clear()


def test_predict_returns_plates(client):
    c, fake = client
    r = c.post("/predict", files={"file": ("car.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["plates"] == [{"text": "34ABC123", "box": [1, 2, 30, 12], "confidence": 0.9123}]
    assert body["ms"] == 12.3 and body["backend"] == "pytorch"
    assert fake.shapes == [(48, 64, 3)]  # RGB array handed to the reader


def test_predict_rejects_non_image(client):
    c, _ = client
    r = c.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_health(client):
    c, _ = client
    assert c.get("/health").json() == {"status": "ok", "backend": "pytorch"}


# --- real models (skipped when weights or ultralytics are missing) ----------
models = pytest.mark.skipif(not (ROOT / "models/plate_detection.pt").exists(), reason="weights not present")


@models
@pytest.mark.parametrize("ext", ["pt", "onnx"])
def test_real_pipeline_runs_on_blank_image(ext):
    pytest.importorskip("ultralytics")
    det, ocr = ROOT / f"models/plate_detection.{ext}", ROOT / f"models/plate_reading.{ext}"
    if not det.exists():
        pytest.skip(f"{det.name} not exported")
    from anpr.pipeline import PlateReader

    r = PlateReader(det, ocr)(np.full((480, 640, 3), 127, np.uint8))
    assert r.plates == [] and r.ms > 0
