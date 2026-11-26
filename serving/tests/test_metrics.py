"""TP5 : tests du monitoring, sans réseau (même principe que test_api.py).

À lancer depuis la racine du projet :
    pytest -q serving/tests
"""
import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

ROOT = Path(__file__).resolve().parents[2]
os.environ["MODEL_PATH"] = str(ROOT / "models" / "model.joblib")
sys.path.insert(0, str(ROOT / "serving"))

import monitoring  # noqa: E402
from app import app  # noqa: E402

client = TestClient(app)
SETOSA = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


def read_metric(name: str, **labels) -> float:
    """Lit /metrics comme le ferait Prometheus, et renvoie la valeur demandée."""
    text = client.get("/metrics").text
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name == name and all(sample.labels.get(k) == v for k, v in labels.items()):
                return sample.value
    return 0.0


def test_metrics_endpoint_is_prometheus_text():
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    assert "iris_predictions_total" in r.text


def test_prediction_is_counted_by_species():
    before = read_metric("iris_predictions_total", species="setosa")
    client.post("/predict", json=SETOSA)
    assert read_metric("iris_predictions_total", species="setosa") == before + 1


def test_latency_is_recorded():
    before = read_metric("iris_prediction_latency_seconds_count")
    client.post("/predict", json=SETOSA)
    assert read_metric("iris_prediction_latency_seconds_count") == before + 1


def test_invalid_request_is_counted_as_422():
    before = read_metric("iris_http_requests_total", endpoint="/predict", status="422")
    client.post("/predict", json={"sepal_length": -1})
    assert read_metric("iris_http_requests_total", endpoint="/predict", status="422") == before + 1


def test_unknown_path_goes_to_autre():
    client.get("/nimporte-quoi")
    assert read_metric("iris_http_requests_total", endpoint="autre", status="404") >= 1


def test_drift_is_near_zero_for_average_flowers():
    monitoring.reset_window()
    average = {name: monitoring.REFERENCE[name]["mean"] for name in monitoring.FEATURES}
    for _ in range(10):
        client.post("/predict", json=average)
    for name in monitoring.FEATURES:
        assert abs(read_metric("iris_feature_drift_zscore", feature=name)) < 0.01


def test_drift_is_detected_for_big_petals():
    monitoring.reset_window()
    big = dict(SETOSA, petal_length=9.0, petal_width=3.5)
    for _ in range(10):
        client.post("/predict", json=big)
    assert read_metric("iris_feature_drift_zscore", feature="petal_length") > 2
    assert read_metric("iris_feature_drift_zscore", feature="petal_width") > 2
