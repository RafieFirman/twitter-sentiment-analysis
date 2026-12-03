"""Muat dan periksa dataset Twitter Sentiment Analysis."""

from pathlib import Path

import pandas as pd

COLUMNS = ["id", "label", "tweet"]
LABEL_NAMES = {0: "Positive", 1: "Negative"}


def _perbaiki_encoding(teks):
    """Perbaiki teks UTF-8 yang tersimpan sebagai latin-1 (mojibake)."""
    try:
        return teks.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return teks


def load_data(path, perbaiki_mojibake=True):
    """Muat CSV, validasi kolom, dan normalisasi tipe data."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {path}")

    try:
        df = pd.read_csv(
            path,
            sep=";",
            usecols=COLUMNS,
            encoding="utf-8",
            dtype={"id": "Int64", "label": "Int64", "tweet": "string"},
            low_memory=False,
        )
    except ValueError as exc:
        raise ValueError(f"Kolom wajib {COLUMNS} tidak lengkap di {path}: {exc}") from exc

    for kolom in ("id", "label"):
        df[kolom] = pd.to_numeric(df[kolom], errors="coerce").astype("Int64")
    if df[["id", "label"]].isna().any().any():
        raise ValueError("Kolom id/label mengandung nilai tidak valid.")

    label_tidak_valid = sorted(set(df["label"].tolist()) - set(LABEL_NAMES))
    if label_tidak_valid:
        raise ValueError(f"Label tidak dikenal: {label_tidak_valid}")

    if perbaiki_mojibake:
        df["tweet"] = df["tweet"].map(
            lambda teks: _perbaiki_encoding(teks) if isinstance(teks, str) else teks
        ).astype("string")

    return df[COLUMNS]


def summarize_data(df):
    """Kembalikan statistik awal dataset sebagai dictionary."""
    persentase = df["label"].value_counts(normalize=True).sort_index() * 100
    return {
        "jumlah_baris": int(df.shape[0]),
        "jumlah_kolom": int(df.shape[1]),
        "kolom": list(df.columns),
        "tipe_data": {k: str(v) for k, v in df.dtypes.items()},
        "missing_values": {k: int(v) for k, v in df.isna().sum().items()},
        "distribusi_label": {
            int(k): int(v) for k, v in df["label"].value_counts().sort_index().items()
        },
        "persentase_label": {
            int(k): round(float(v), 2) for k, v in persentase.items()
        },
        "duplikat": int(df.duplicated().sum()),
    }


def print_dataset_summary(df, n_contoh=5):
    """Cetak ringkasan dataset dan beberapa contoh tweet."""
    ringkasan = summarize_data(df)

    print("=== Informasi Dataset ===")
    print(f"Ukuran: {ringkasan['jumlah_baris']} baris x {ringkasan['jumlah_kolom']} kolom")
    print(f"Kolom: {', '.join(ringkasan['kolom'])}")

    print("\nTipe data:")
    for kolom, tipe in ringkasan["tipe_data"].items():
        print(f"  {kolom}: {tipe}")

    print("\nMissing values:")
    for kolom, jumlah in ringkasan["missing_values"].items():
        print(f"  {kolom}: {jumlah}")

    print("\nDistribusi label:")
    for label, jumlah in ringkasan["distribusi_label"].items():
        persen = ringkasan["persentase_label"][label]
        print(f"  {label} ({LABEL_NAMES[label]}): {jumlah} ({persen:.2f}%)")

    print(f"\nDuplikat penuh: {ringkasan['duplikat']}")

    print(f"\nContoh {n_contoh} tweet:")
    for _, baris in df.head(n_contoh).iterrows():
        teks = str(baris["tweet"])[:120]
        print(f"  [{baris['id']}] {LABEL_NAMES[baris['label']]}: {teks}")

    return ringkasan


if __name__ == "__main__":
    dataset = load_data(Path(__file__).resolve().parents[2] / "train_tweet.csv")
    print_dataset_summary(dataset)
