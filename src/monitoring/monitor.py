"""Modul monitoring prediksi sentimen menggunakan JSON.

Penyimpanan ini membaca dan menulis ulang seluruh file JSON. Pola tersebut
sesuai untuk prototipe dan penggunaan lokal bervolume rendah, tetapi tidak
dirancang untuk penggunaan multi-user berskala besar atau trafik tinggi.
"""

import json
import logging
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]

MONITORING_DIR = ROOT / "reports" / "monitoring"
LOG_PATH = MONITORING_DIR / "prediction_logs.json"

# Lock sederhana agar operasi baca-tulis file tidak saling bertabrakan
# dalam satu proses Uvicorn.
_lock = threading.Lock()


def initialize_monitoring():
    """Membuat direktori dan file JSON jika belum tersedia."""

    MONITORING_DIR.mkdir(parents=True, exist_ok=True)

    if not LOG_PATH.exists():
        _write_predictions([])


def _write_predictions(predictions):
    """Menulis daftar prediksi ke file JSON secara atomik."""

    MONITORING_DIR.mkdir(parents=True, exist_ok=True)

    temp_path = LOG_PATH.with_name(LOG_PATH.name + ".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(
            {"predictions": predictions},
            file,
            indent=4,
            ensure_ascii=False,
        )

    temp_path.replace(LOG_PATH)


def _backup_corrupt_log():
    """Menyimpan salinan file log yang rusak sebelum ditimpa."""

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = LOG_PATH.with_name(
        f"prediction_logs.corrupt-{timestamp}.json"
    )

    try:
        shutil.copy2(LOG_PATH, backup_path)
        logger.warning(
            "File log monitoring rusak. Salinan disimpan di %s",
            backup_path,
        )
    except OSError as exc:
        logger.warning(
            "File log monitoring rusak dan gagal dicadangkan: %s",
            exc,
        )


def _read_predictions():
    """Membaca daftar prediksi dengan penanganan file kosong atau rusak."""

    initialize_monitoring()

    try:
        with open(LOG_PATH, "r", encoding="utf-8") as file:
            content = file.read().strip()

        if not content:
            return []

        data = json.loads(content)
        predictions = (
            data.get("predictions")
            if isinstance(data, dict)
            else data
        )

        if not isinstance(predictions, list):
            raise ValueError("Struktur log monitoring tidak valid.")

        return predictions

    except (json.JSONDecodeError, ValueError):
        _backup_corrupt_log()
        return []

    except OSError as exc:
        logger.warning("Tidak dapat membaca log monitoring: %s", exc)
        return []


def log_prediction(result, original_text, model_version):
    """Menyimpan hasil prediksi ke JSON.

    Teks tweet mentah tidak disimpan. Hanya metadata yang diperlukan untuk
    monitoring yang dicatat.
    """

    probabilities = result["probabilities"]

    with _lock:
        predictions = _read_predictions()

        next_id = max(
            (
                int(record.get("id", 0))
                for record in predictions
                if isinstance(record, dict)
            ),
            default=0,
        ) + 1

        new_record = {
            "id": next_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "sentiment": result["sentiment"],
            "predicted_label": int(result["predicted_label"]),
            "probabilities": {
                "Positive": float(probabilities["Positive"]),
                "Negative": float(probabilities["Negative"]),
            },
            "input_length": len(original_text),
            "processed_length": len(result["processed_text"]),
            "model_version": model_version,
        }

        predictions.append(new_record)
        _write_predictions(predictions)

    return new_record


def get_monitoring_summary():
    """Menghasilkan ringkasan aktivitas prediksi."""

    with _lock:
        predictions = _read_predictions()

    sentiment_distribution = {
        "Positive": 0,
        "Negative": 0,
    }

    model_distribution = {}

    for record in predictions:
        sentiment = record.get("sentiment")
        model = record.get("model_version")

        if sentiment in sentiment_distribution:
            sentiment_distribution[sentiment] += 1

        if model is not None:
            model_distribution[model] = (
                model_distribution.get(model, 0) + 1
            )

    last_prediction_at = None
    if predictions:
        last_prediction_at = predictions[-1].get("timestamp_utc")

    return {
        "total_predictions": len(predictions),
        "sentiment_distribution": sentiment_distribution,
        "model_distribution": model_distribution,
        "last_prediction_at": last_prediction_at,
    }


def get_monitoring_history(limit=10):
    """Mengembalikan riwayat prediksi terbaru, terbaru lebih dulu."""

    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        raise ValueError("limit harus berupa bilangan bulat non-negatif.")

    with _lock:
        predictions = _read_predictions()

    if limit == 0:
        return []

    return list(reversed(predictions[-limit:]))


# Pastikan file monitoring tersedia saat modul pertama kali dimuat.
initialize_monitoring()
