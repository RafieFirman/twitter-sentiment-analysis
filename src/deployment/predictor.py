
"""Modul prediksi sentimen tweet menggunakan Logistic Regression."""

from pathlib import Path

import joblib

from src.preprocessing.text_preprocessing import preprocess_text


# Menentukan root directory project
ROOT = Path(__file__).resolve().parents[2]

# Lokasi model
MODEL_PATH = (
    ROOT
    / "artifacts"
    / "models"
    / "logistic_regression_bow_pipeline.joblib"
)

# Label sentimen
LABEL_MAPPING = {
    0: "Positive",
    1: "Negative",
}


# Cache model agar hanya dimuat sekali saat pertama kali dibutuhkan.
_model = None


def load_model():
    """Memuat model Logistic Regression yang telah dilatih."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def get_model():
    """Mengembalikan model, memuatnya secara lazy jika belum tersedia.

    Pemuatan lazy menjaga modul API tetap dapat diimpor dan endpoint
    health tetap dapat merespons walaupun artefak model belum tersedia.
    """

    global _model

    if _model is None:
        _model = load_model()

    return _model


def predict_sentiment(text):
    """
    Melakukan preprocessing dan prediksi sentimen tweet.

    Parameters
    ----------
    text : str
        Teks tweet yang akan diprediksi.

    Returns
    -------
    dict
        Hasil prediksi sentimen dan probabilitas.
    """

    # Validasi input
    if not isinstance(text, str):
        raise TypeError("Input harus berupa string.")

    if not text.strip():
        raise ValueError("Teks tweet tidak boleh kosong.")

    # Preprocessing teks
    processed_text = preprocess_text(text)

    if not processed_text:
        raise ValueError(
            "Teks tidak memiliki kata yang dapat diproses."
        )

    # Prediksi kelas
    loaded_model = get_model()

    prediction = int(loaded_model.predict([processed_text])[0])

    sentiment = LABEL_MAPPING[prediction]

    # Mengambil probabilitas prediksi
    probabilities = loaded_model.predict_proba([processed_text])[0]

    probability_result = {
        LABEL_MAPPING[int(class_label)]: float(probability)
        for class_label, probability
        in zip(loaded_model.classes_, probabilities)
    }

    return {
        "original_text": text,
        "processed_text": processed_text,
        "predicted_label": prediction,
        "sentiment": sentiment,
        "probabilities": probability_result,
    }
