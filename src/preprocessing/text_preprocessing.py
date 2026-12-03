"""Fungsi preprocessing teks tweet yang reusable untuk training dan prediksi."""

import json
import re
from functools import lru_cache
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_PATTERN = re.compile(r"@\w+")
HASHTAG_PATTERN = re.compile(r"#(?=\w)")
NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]+")
SPACE_PATTERN = re.compile(r"\s+")
AMPN_PATTERN = re.compile(r"&(?:amp|gt|lt);?")
ELONGASI_PATTERN = re.compile(r"([a-z])\1{2,}")
KONTRAKSI_PATTERN = re.compile(r"\b[a-z]+(?:['\u2018\u2019][a-z]+)?\b")
NEGASI = {"not", "no", "nor", "never"}
KONTRAKSI = {
    "ain't": "am not",
    "aren't": "are not",
    "can't": "can not",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "isn't": "is not",
    "mightn't": "might not",
    "mustn't": "must not",
    "needn't": "need not",
    "shan't": "shall not",
    "shouldn't": "should not",
    "wasn't": "was not",
    "weren't": "were not",
    "won't": "will not",
    "wouldn't": "would not",
    "aint": "am not",
    "arent": "are not",
    "cant": "can not",
    "couldnt": "could not",
    "didnt": "did not",
    "doesnt": "does not",
    "dont": "do not",
    "hadnt": "had not",
    "hasnt": "has not",
    "havent": "have not",
    "isnt": "is not",
    "mightnt": "might not",
    "mustnt": "must not",
    "neednt": "need not",
    "shant": "shall not",
    "shouldnt": "should not",
    "wasnt": "was not",
    "werent": "were not",
    "wont": "will not",
    "wouldnt": "would not",
    "i'm": "i am",
    "i've": "i have",
    "i'd": "i would",
    "i'll": "i will",
    "you're": "you are",
    "you've": "you have",
    "you'd": "you would",
    "you'll": "you will",
    "we're": "we are",
    "we've": "we have",
    "we'd": "we would",
    "we'll": "we will",
    "they're": "they are",
    "they've": "they have",
    "they'd": "they would",
    "they'll": "they will",
    "he's": "he is",
    "she's": "she is",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "what's": "what is",
    "who's": "who is",
    "let's": "let us",
    "im": "i am",
    "ive": "i have",
    "youre": "you are",
    "theyre": "they are",
    "gonna": "going to",
    "wanna": "want to",
    "u": "you",
    "ur": "your",
    "bihday": "birthday",
    "bihdays": "birthdays",
    "nt": "not",
    "bt": "but",
    "luv": "love",
    "thx": "thank",
    "plz": "please",
}


@lru_cache(maxsize=1)
def _pastikan_nltk():
    """Pastikan corpus NLTK yang diperlukan sudah terunduh."""
    for sumber in ("corpora/stopwords", "tokenizers/punkt_tab"):
        try:
            nltk.data.find(sumber)
        except LookupError as exc:
            raise RuntimeError(
                "Resource NLTK belum tersedia. Jalankan: "
                "python -m nltk.downloader stopwords punkt punkt_tab"
            ) from exc


@lru_cache(maxsize=1)
def _stopwords_inggris():
    """Ambil stopword Inggris tanpa kata negasi."""
    _pastikan_nltk()
    return set(stopwords.words("english")) - NEGASI


def _normalisasi_kontraksi(teks):
    """Ubah kontraksi dan slang bahasa Inggris menjadi bentuk lengkap."""

    def ganti(match):
        kata = match.group(0).replace("\u2018", "'").replace("\u2019", "'")
        return KONTRAKSI.get(kata, kata)

    return KONTRAKSI_PATTERN.sub(ganti, teks)


def clean_text(teks):
    """Case folding, normalisasi teks, hapus URL/mention/# dan karakter khusus."""
    if not isinstance(teks, str):
        return ""
    teks = teks.lower()
    teks = URL_PATTERN.sub(" ", teks)
    teks = MENTION_PATTERN.sub(" ", teks)
    teks = HASHTAG_PATTERN.sub(" ", teks)
    teks = AMPN_PATTERN.sub(" ", teks)
    teks = _normalisasi_kontraksi(teks)
    teks = ELONGASI_PATTERN.sub(r"\1\1", teks)
    teks = NON_ALPHA_PATTERN.sub(" ", teks)
    teks = _normalisasi_kontraksi(teks)
    return SPACE_PATTERN.sub(" ", teks).strip()


def tokenize(teks):
    """Tokenisasi menggunakan NLTK word_tokenize."""
    _pastikan_nltk()
    return word_tokenize(teks) if teks else []


def remove_stopwords(tokens):
    """Hapus stopword Inggris tetapi pertahankan kata negasi."""
    daftar_stopword = _stopwords_inggris()
    return [token for token in tokens if token not in daftar_stopword]


def stem_tokens(tokens):
    """Terapkan Porter Stemmer pada setiap token."""
    stemmer = PorterStemmer()
    return [stemmer.stem(token) for token in tokens]


def preprocess_text(teks, return_steps=False):
    """Jalankan seluruh pipeline preprocessing pada satu teks."""
    teks_bersih = clean_text(teks)
    token = tokenize(teks_bersih)
    token_tanpa_stopword = remove_stopwords(token)
    token_stem = stem_tokens(token_tanpa_stopword)
    teks_akhir = " ".join(token_stem)

    if return_steps:
        return {
            "clean_text": teks_bersih,
            "tokens": token,
            "tokens_no_stopwords": token_tanpa_stopword,
            "tokens_stemmed": token_stem,
            "processed_text": teks_akhir,
        }
    return teks_akhir


def preprocess_dataset(df, kolom_teks="tweet"):
    """Bersihkan dataset dan kembalikan dataframe baru beserta laporan."""
    if kolom_teks not in df.columns:
        raise ValueError(f"Kolom '{kolom_teks}' tidak ditemukan pada dataset.")

    jumlah_awal = len(df)
    proses = df.dropna(subset=[kolom_teks]).copy()
    missing_dibuang = jumlah_awal - len(proses)

    proses = proses.drop_duplicates(subset=[kolom_teks], keep="first").copy()
    duplikat_dibuang = jumlah_awal - missing_dibuang - len(proses)

    langkah = [preprocess_text(teks, return_steps=True) for teks in proses[kolom_teks]]
    proses["text_original"] = proses[kolom_teks]
    proses["clean_text"] = [item["clean_text"] for item in langkah]
    proses["tokens"] = [item["tokens"] for item in langkah]
    proses["tokens_no_stopwords"] = [item["tokens_no_stopwords"] for item in langkah]
    proses["tokens_stemmed"] = [item["tokens_stemmed"] for item in langkah]
    proses["processed_text"] = [item["processed_text"] for item in langkah]

    proses = proses.reset_index(drop=True)
    proses["teks_kosong"] = proses["processed_text"].eq("")
    kosong = int(proses["teks_kosong"].sum())

    laporan = {
        "jumlah_awal": jumlah_awal,
        "missing_dibuang": missing_dibuang,
        "duplikat_dibuang": duplikat_dibuang,
        "teks_kosong_setelah_preprocessing": kosong,
        "jumlah_akhir": len(proses),
        "distribusi_label_akhir": {
            int(k): int(v) for k, v in proses["label"].value_counts().sort_index().items()
        },
        "missing_values_akhir": {
            k: int(v) for k, v in proses.isna().sum().items()
        },
        "duplikat_akhir": int(proses[kolom_teks].duplicated().sum()),
        "duplikat_teks_terproses": int(proses["processed_text"].duplicated().sum()),
    }
    return proses, laporan


def print_preprocessing_report(laporan):
    """Cetak laporan hasil preprocessing."""
    print("=== Laporan Preprocessing ===")
    print(f"Jumlah awal: {laporan['jumlah_awal']}")
    print(f"Missing value dibuang: {laporan['missing_dibuang']}")
    print(f"Duplikat dibuang: {laporan['duplikat_dibuang']}")
    print(f"Teks kosong setelah preprocessing: {laporan['teks_kosong_setelah_preprocessing']}")
    print(f"Jumlah akhir: {laporan['jumlah_akhir']}")
    print(f"Distribusi label akhir: {laporan['distribusi_label_akhir']}")
    print(f"Missing values akhir: {laporan['missing_values_akhir']}")
    print(f"Duplikat akhir: {laporan['duplikat_akhir']}")
    print(f"Duplikat teks terproses: {laporan['duplikat_teks_terproses']}")
    return laporan


def parse_tokens(nilai):
    """Ubah kolom token JSON dari CSV menjadi list."""
    if isinstance(nilai, str):
        return json.loads(nilai)
    if nilai is None:
        return []
    return list(nilai)


if __name__ == "__main__":
    from src.data.load_data import load_data

    root = Path(__file__).resolve().parents[2]
    dataset = load_data(root / "train_tweet.csv")
    hasil, laporan = preprocess_dataset(dataset)
    print_preprocessing_report(laporan)

    tujuan = root / "data" / "processed" / "train_processed.csv"
    kolom_tersimpan = [
        "id",
        "label",
        "tweet",
        "clean_text",
        "tokens",
        "tokens_no_stopwords",
        "tokens_stemmed",
        "processed_text",
        "teks_kosong",
    ]
    hasil_csv = hasil.copy()
    for kolom in ("tokens", "tokens_no_stopwords", "tokens_stemmed"):
        hasil_csv[kolom] = hasil_csv[kolom].map(json.dumps)
    hasil_csv[kolom_tersimpan].to_csv(tujuan, index=False, encoding="utf-8")
    print(f"Dataset hasil preprocessing disimpan di: {tujuan}")
