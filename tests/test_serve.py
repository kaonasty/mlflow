"""
tests/test_serve.py — API integration tests for the staging environment

Run inside the staging container or locally:
    pytest tests/test_serve.py -v

These tests use httpx to call the running FastAPI app.
"""

import pytest
import httpx

BASE_URL = "http://localhost:8080"
client   = httpx.Client(base_url=BASE_URL, timeout=10.0)


class TestHealth:
    def test_health_returns_200(self):
        r = client.get("/health")
        assert r.status_code == 200

    def test_health_body(self):
        body = client.get("/health").json()
        assert body["status"] == "healthy"
        assert "environment" in body
        assert "model_stage" in body
        assert "uptime_s" in body

    def test_model_info(self):
        r = client.get("/model-info")
        assert r.status_code == 200
        body = r.json()
        assert "model_type" in body
        assert "parameters" in body


class TestPredict:
    SETOSA     = {"sepal_length": 5.1, "sepal_width": 3.5,
                   "petal_length": 1.4, "petal_width": 0.2}
    VERSICOLOR = {"sepal_length": 6.7, "sepal_width": 3.1,
                   "petal_length": 4.7, "petal_width": 1.5}
    VIRGINICA  = {"sepal_length": 6.3, "sepal_width": 3.3,
                   "petal_length": 6.0, "petal_width": 2.5}

    def _predict(self, features: dict) -> dict:
        r = client.post("/predict", json=features)
        assert r.status_code == 200
        return r.json()

    def test_predict_setosa(self):
        body = self._predict(self.SETOSA)
        assert body["predicted_label"] == "setosa"
        assert body["confidence"] > 0.8

    def test_predict_versicolor(self):
        body = self._predict(self.VERSICOLOR)
        assert body["predicted_label"] == "versicolor"

    def test_predict_virginica(self):
        body = self._predict(self.VIRGINICA)
        assert body["predicted_label"] == "virginica"

    def test_response_structure(self):
        body = self._predict(self.SETOSA)
        assert "predicted_class_id" in body
        assert "predicted_label"    in body
        assert "confidence"         in body
        assert "probabilities"      in body
        assert "model_uri"          in body
        assert "environment"        in body

    def test_probabilities_sum_to_one(self):
        body  = self._predict(self.SETOSA)
        total = sum(body["probabilities"].values())
        assert abs(total - 1.0) < 1e-4

    def test_invalid_payload_returns_422(self):
        r = client.post("/predict", json={"bad_field": 99})
        assert r.status_code == 422
