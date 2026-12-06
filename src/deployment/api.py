"""API FastAPI untuk prediksi sentimen dan penyajian frontend React."""

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.deployment import predictor
from src.monitoring.monitor import (
    get_monitoring_history,
    get_monitoring_summary,
    log_prediction,
)

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = ROOT / "frontend" / "dist"
INDEX_FILE = FRONTEND_DIST / "index.html"
ASSETS_DIR = FRONTEND_DIST / "assets"

MODEL_VERSION = "logistic_regression_bow_pipeline"

BUILD_INSTRUCTIONS = (
    "Frontend belum dibangun. Jalankan perintah berikut dari folder "
    "frontend: npm install lalu npm run build."
)

app = FastAPI(
    title="Twitter Sentiment Analysis API",
    description=(
        "REST API untuk prediksi sentimen tweet dan monitoring hasil "
        "prediksi. Aplikasi berjalan secara lokal."
    ),
    version="1.0.0",
)


@app.middleware("http")
async def disable_api_cache(request: Request, call_next):
    """Mengatur cache agar data monitoring dan build frontend selalu segar."""

    response = await call_next(request)

    path = request.url.path
    content_type = response.headers.get("content-type", "")

    if path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    elif path.startswith("/assets/"):
        response.headers["Cache-Control"] = (
            "public, max-age=31536000, immutable"
        )
    elif content_type.startswith("text/html"):
        response.headers["Cache-Control"] = "no-store"

    return response


class PredictRequest(BaseModel):
    """Payload request untuk endpoint prediksi."""

    text: str = Field(
        ...,
        min_length=1,
        description="Teks tweet yang akan dianalisis.",
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):
        if not isinstance(value, str):
            raise ValueError("Teks tweet harus berupa string.")

        if not value.strip():
            raise ValueError("Teks tweet tidak boleh kosong atau hanya spasi.")

        return value


def _index_response():
    """Mengembalikan index.html atau pesan build jika belum tersedia."""

    if not INDEX_FILE.is_file():
        raise HTTPException(status_code=503, detail=BUILD_INSTRUCTIONS)

    return FileResponse(INDEX_FILE)


@app.get("/api/health", tags=["system"])
def health():
    """Status backend, model, dan hasil build frontend."""

    model_available = predictor.MODEL_PATH.is_file()

    return {
        "status": "ok" if model_available else "degraded",
        "model": {
            "name": "Logistic Regression",
            "features": "Bag of Words",
            "version": MODEL_VERSION,
            "available": model_available,
        },
        "frontend_built": INDEX_FILE.is_file(),
    }


@app.post("/api/predict", tags=["prediction"])
def predict(payload: PredictRequest):
    """Memprediksi sentimen satu tweet dan mencatatnya ke monitoring."""

    try:
        result = predictor.predict_sentiment(payload.text)

    except FileNotFoundError:
        logger.exception("Artefak model tidak ditemukan.")
        raise HTTPException(
            status_code=503,
            detail=(
                "Model prediksi tidak tersedia. Pastikan artefak "
                "logistic_regression_bow_pipeline.joblib tersedia."
            ),
        ) from None

    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    except Exception:
        logger.exception("Prediksi gagal diproses.")
        raise HTTPException(
            status_code=500,
            detail="Terjadi kesalahan saat memproses prediksi.",
        ) from None

    record = None
    try:
        record = log_prediction(
            result,
            original_text=payload.text,
            model_version=MODEL_VERSION,
        )
    except Exception:
        logger.exception("Hasil prediksi gagal dicatat ke monitoring.")

    response = dict(result)
    response["model_version"] = MODEL_VERSION
    response["record_id"] = record["id"] if record else None
    response["recorded"] = record is not None

    return response


@app.get("/api/monitoring/summary", tags=["monitoring"])
def monitoring_summary():
    """Ringkasan total prediksi dan distribusinya."""

    try:
        return get_monitoring_summary()
    except Exception:
        logger.exception("Gagal membaca ringkasan monitoring.")
        raise HTTPException(
            status_code=500,
            detail="Gagal membaca ringkasan monitoring.",
        ) from None


@app.get("/api/monitoring/history", tags=["monitoring"])
def monitoring_history(
    limit: int = Query(
        default=10,
        ge=1,
        le=100,
        description="Jumlah riwayat prediksi terbaru yang dikembalikan.",
    ),
):
    """Riwayat prediksi terbaru untuk halaman utama."""

    try:
        predictions = get_monitoring_history(limit=limit)
    except Exception:
        logger.exception("Gagal membaca riwayat monitoring.")
        raise HTTPException(
            status_code=500,
            detail="Gagal membaca riwayat monitoring.",
        ) from None

    return {"predictions": predictions}


@app.get("/", include_in_schema=False)
def serve_index():
    """Menyajikan halaman utama React."""

    return _index_response()


if ASSETS_DIR.is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=ASSETS_DIR),
        name="assets",
    )


@app.get("/{full_path:path}", include_in_schema=False)
def serve_frontend(full_path: str):
    """Menyajikan aset frontend dan fallback SPA.

    Route API yang tidak dikenal tetap mengembalikan 404 dan tidak
    diarahkan ke index.html.
    """

    if full_path == "api" or full_path.startswith("api/"):
        raise HTTPException(
            status_code=404,
            detail="Endpoint API tidak ditemukan.",
        )

    if not INDEX_FILE.is_file():
        raise HTTPException(status_code=503, detail=BUILD_INSTRUCTIONS)

    if full_path:
        distribution_root = FRONTEND_DIST.resolve()
        candidate = (FRONTEND_DIST / full_path).resolve()

        try:
            candidate.relative_to(distribution_root)
        except ValueError:
            raise HTTPException(
                status_code=404,
                detail="File tidak ditemukan.",
            ) from None

        if candidate.is_file():
            return FileResponse(candidate)

        # Permintaan file statis yang tidak ada tidak boleh jatuh ke SPA.
        if Path(full_path).suffix:
            raise HTTPException(
                status_code=404,
                detail="File tidak ditemukan.",
            )

    return _index_response()
