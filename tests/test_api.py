import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def client():
    if not (ROOT / "models" / "model.joblib").exists():
        from src.train import main
        main()
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def sample():
    return json.loads((ROOT / "examples" / "sample_request.json").read_text())


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_model_info_lists_30_features(client):
    info = client.get("/model-info").json()
    assert len(info["feature_names"]) == 30
    assert info["test_metrics"]["roc_auc"] > 0.95


def test_predict_known_malignant(client, sample):
    r = client.post("/predict", json=sample)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] == "malignant"
    assert 0.0 <= body["probability_malignant"] <= 1.0


def test_batch(client, sample):
    r = client.post("/predict/batch", json={"records": [sample, sample]})
    assert r.status_code == 200
    assert len(r.json()) == 2


def test_missing_feature_rejected(client, sample):
    bad = dict(sample["features"])
    bad.pop(next(iter(bad)))
    r = client.post("/predict", json={"features": bad})
    assert r.status_code == 422
    assert r.json()["detail"]["missing"]


def test_unknown_feature_rejected(client, sample):
    bad = dict(sample["features"]) | {"not a feature": 1.0}
    r = client.post("/predict", json={"features": bad})
    assert r.status_code == 422
