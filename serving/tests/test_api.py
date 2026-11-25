"""Tests de l'API, sans réseau : on pointe MODEL_PATH vers le modèle local.

À lancer depuis la racine du projet, après `dvc repro` (ou `dvc pull`) :
    pytest -q serving/tests
"""
import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
os.environ["MODEL_PATH"] = str(ROOT / "models" / "model.joblib")
sys.path.insert(0, str(ROOT / "serving"))

from app import app  # noqa: E402

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_setosa():
    r = client.post("/predict", json={
        "sepal_length": 5.1, "sepal_width": 3.5,
        "petal_length": 1.4, "petal_width": 0.2,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["species"] == "setosa"
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3


def test_predict_rejects_invalid_input():
    r = client.post("/predict", json={"sepal_length": -1})
    assert r.status_code == 422  # validation Pydantic
