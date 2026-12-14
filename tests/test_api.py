import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


@pytest.fixture()
def client(models_dir, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(models_dir / "model.int8.onnx"))
    monkeypatch.setenv("METADATA_PATH", str(models_dir / "model.json"))
    with TestClient(app) as test_client:
        yield test_client


def png_bytes(color=(150, 150, 150)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (80, 80), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_health(client):
    assert client.get("/health").json()["model_loaded"] is True


def test_predict_image(client):
    response = client.post("/predict", files={"file": ("part.png", png_bytes(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in ("good", "defect") and body["filename"] == "part.png"


def test_rejects_non_images(client):
    response = client.post("/predict", files={"file": ("notes.txt", b"not an image", "text/plain")})
    assert response.status_code == 400


def test_no_model_returns_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.onnx"))
    with TestClient(app) as test_client:
        response = test_client.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")})
        assert response.status_code == 503
