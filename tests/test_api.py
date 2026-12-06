"""Pengujian API FastAPI dan monitoring prediksi."""

import json
import re
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.deployment import api as api_module  # noqa: E402
from src.deployment import predictor  # noqa: E402
from src.monitoring import monitor  # noqa: E402

POSITIVE_TEXT = "I really love this product!"
NEGATIVE_TEXT = "racist hate speech is terrible"

FRONTEND_BUILT = api_module.INDEX_FILE.is_file()
requires_frontend = pytest.mark.skipif(
    not FRONTEND_BUILT,
    reason="frontend/dist belum dibangun. Jalankan npm run build.",
)


@pytest.fixture(autouse=True)
def isolated_monitoring(tmp_path, monkeypatch):
    """Mengarahkan log monitoring ke direktori sementara per test."""

    monitoring_dir = tmp_path / "monitoring"
    log_path = monitoring_dir / "prediction_logs.json"

    monkeypatch.setattr(monitor, "MONITORING_DIR", monitoring_dir)
    monkeypatch.setattr(monitor, "LOG_PATH", log_path)

    monitor.initialize_monitoring()

    return log_path


@pytest.fixture
def client():
    return TestClient(api_module.app)


def read_log(log_path):
    with open(log_path, "r", encoding="utf-8") as file:
        return json.load(file)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def test_health_endpoint(client):
    response = client.get("/api/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert data["model"]["name"] == "Logistic Regression"
    assert data["model"]["features"] == "Bag of Words"
    assert data["model"]["available"] is True
    assert data["model"]["version"] == api_module.MODEL_VERSION


def test_docs_endpoint_available(client):
    response = client.get("/docs")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


@pytest.mark.parametrize(
    "path",
    ["/api/health", "/api/monitoring/summary", "/api/monitoring/history"],
)
def test_api_responses_disable_browser_cache(client, path):
    response = client.get(path)

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"


# ---------------------------------------------------------------------------
# Prediksi
# ---------------------------------------------------------------------------


def test_predict_positive(client):
    response = client.post(
        "/api/predict",
        json={"text": POSITIVE_TEXT},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["sentiment"] == "Positive"
    assert data["predicted_label"] == 0
    assert data["original_text"] == POSITIVE_TEXT
    assert data["processed_text"]
    assert set(data["probabilities"]) == {"Positive", "Negative"}
    assert data["recorded"] is True
    assert data["record_id"] == 1


def test_predict_negative(client):
    response = client.post(
        "/api/predict",
        json={"text": NEGATIVE_TEXT},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["sentiment"] == "Negative"
    assert data["predicted_label"] == 1
    assert data["probabilities"]["Negative"] > 0


@pytest.mark.parametrize("text", ["", "   ", "\n\t", "  \r\n  "])
def test_predict_blank_text_rejected(client, text):
    response = client.post(
        "/api/predict",
        json={"text": text},
    )

    assert response.status_code == 422


def test_predict_non_string_rejected(client):
    response = client.post(
        "/api/predict",
        json={"text": 123},
    )

    assert response.status_code == 422


def test_predict_missing_text_field(client):
    response = client.post("/api/predict", json={})

    assert response.status_code == 422


def test_predict_text_without_words(client, isolated_monitoring):
    response = client.post(
        "/api/predict",
        json={"text": "!!! ???"},
    )

    assert response.status_code == 400
    assert read_log(isolated_monitoring)["predictions"] == []


def test_predictor_rejects_non_string():
    with pytest.raises(TypeError):
        predictor.predict_sentiment(123)


def test_predict_when_model_missing(client, monkeypatch, tmp_path):
    monkeypatch.setattr(
        predictor,
        "MODEL_PATH",
        tmp_path / "model-tidak-ada.joblib",
    )
    monkeypatch.setattr(predictor, "_model", None)

    response = client.post(
        "/api/predict",
        json={"text": POSITIVE_TEXT},
    )

    assert response.status_code == 503

    health = client.get("/api/health").json()

    assert health["status"] == "degraded"
    assert health["model"]["available"] is False


# ---------------------------------------------------------------------------
# Monitoring
# ---------------------------------------------------------------------------


def test_prediction_is_logged_without_raw_text(client, isolated_monitoring):
    client.post("/api/predict", json={"text": POSITIVE_TEXT})

    data = read_log(isolated_monitoring)

    assert len(data["predictions"]) == 1

    record = data["predictions"][0]

    assert record["id"] == 1
    assert record["sentiment"] == "Positive"
    assert record["predicted_label"] == 0
    assert record["input_length"] == len(POSITIVE_TEXT)
    assert record["processed_length"] > 0
    assert record["model_version"] == api_module.MODEL_VERSION
    assert "timestamp_utc" in record
    assert "original_text" not in record

    raw_content = isolated_monitoring.read_text(encoding="utf-8")
    assert POSITIVE_TEXT not in raw_content


def test_monitoring_summary(client):
    client.post("/api/predict", json={"text": POSITIVE_TEXT})
    client.post("/api/predict", json={"text": NEGATIVE_TEXT})

    response = client.get("/api/monitoring/summary")

    assert response.status_code == 200

    summary = response.json()

    assert summary["total_predictions"] == 2
    assert summary["sentiment_distribution"]["Positive"] == 1
    assert summary["sentiment_distribution"]["Negative"] == 1
    assert summary["model_distribution"][api_module.MODEL_VERSION] == 2
    assert summary["last_prediction_at"] is not None


def test_monitoring_history_is_newest_first(client):
    client.post("/api/predict", json={"text": POSITIVE_TEXT})
    client.post("/api/predict", json={"text": NEGATIVE_TEXT})

    response = client.get("/api/monitoring/history?limit=1")

    assert response.status_code == 200

    predictions = response.json()["predictions"]

    assert len(predictions) == 1
    assert predictions[0]["sentiment"] == "Negative"
    assert predictions[0]["id"] == 2


@pytest.mark.parametrize("limit", [0, -1, 101])
def test_monitoring_history_limit_validation(client, limit):
    response = client.get(f"/api/monitoring/history?limit={limit}")

    assert response.status_code == 422


def test_monitoring_summary_when_log_is_empty(isolated_monitoring):
    isolated_monitoring.write_text("", encoding="utf-8")

    summary = monitor.get_monitoring_summary()

    assert summary["total_predictions"] == 0
    assert summary["sentiment_distribution"] == {
        "Positive": 0,
        "Negative": 0,
    }


def test_monitoring_handles_corrupt_log(isolated_monitoring):
    isolated_monitoring.write_text("{ bukan json", encoding="utf-8")

    summary = monitor.get_monitoring_summary()

    assert summary["total_predictions"] == 0

    backups = list(
        isolated_monitoring.parent.glob("prediction_logs.corrupt-*.json")
    )
    assert backups


def test_monitoring_history_limit_zero_returns_empty(isolated_monitoring):
    monitor.log_prediction(
        {
            "sentiment": "Positive",
            "predicted_label": 0,
            "processed_text": "love product",
            "probabilities": {"Positive": 0.9, "Negative": 0.1},
        },
        original_text="I love this product",
        model_version=api_module.MODEL_VERSION,
    )

    assert monitor.get_monitoring_history(limit=0) == []


# ---------------------------------------------------------------------------
# Penyajian frontend
# ---------------------------------------------------------------------------


@requires_frontend
def test_serve_index(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert '<div id="root">' in response.text


@requires_frontend
def test_serve_frontend_asset(client):
    html = client.get("/").text
    match = re.search(r"/assets/[^\"']+\.js", html)

    assert match is not None

    response = client.get(match.group(0))

    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]


@requires_frontend
def test_served_index_disables_browser_cache(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"


@requires_frontend
def test_frontend_asset_is_long_cached(client):
    html = client.get("/").text
    match = re.search(r"/assets/[^\"']+\.js", html)

    assert match is not None

    response = client.get(match.group(0))

    assert response.status_code == 200
    assert (
        response.headers["cache-control"]
        == "public, max-age=31536000, immutable"
    )


@requires_frontend
def test_frontend_fallback_returns_index(client):
    response = client.get("/dashboard")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert '<div id="root">' in response.text


@requires_frontend
def test_missing_static_asset_returns_404(client):
    response = client.get("/assets/tidak-ada.js")

    assert response.status_code == 404


def test_unknown_api_endpoint_returns_404(client):
    response = client.get("/api/tidak-ada")

    assert response.status_code == 404
    assert "text/html" not in response.headers["content-type"]
