"""Unit test untuk fungsi pada src/preprocessing/text_preprocessing.py."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.load_data import load_data  # noqa: E402
from src.preprocessing.text_preprocessing import (  # noqa: E402
    clean_text,
    preprocess_dataset,
    preprocess_text,
    remove_stopwords,
    stem_tokens,
    tokenize,
)


class TestTextPreprocessing(unittest.TestCase):
    def test_clean_text(self):
        teks = "Check this #HappyDay http://example.com @user!!!"
        self.assertEqual(clean_text(teks), "check this happyday")

    def test_clean_text_tanpa_input(self):
        self.assertEqual(clean_text(None), "")

    def test_tokenize(self):
        self.assertEqual(tokenize("not happy but okay"), ["not", "happy", "but", "okay"])

    def test_stopword_dan_negasi(self):
        hasil = remove_stopwords(["this", "is", "not", "good", "but", "never", "sure"])
        self.assertEqual(hasil, ["not", "good", "never", "sure"])

    def test_stemming(self):
        self.assertEqual(stem_tokens(["running", "cats"]), ["run", "cat"])

    def test_pipeline_satu_teks(self):
        hasil = preprocess_text("I am not happy with #ThisProduct @user", return_steps=True)
        self.assertEqual(hasil["clean_text"], "i am not happy with thisproduct")
        self.assertIn("not", hasil["tokens_no_stopwords"])
        self.assertNotIn("am", hasil["tokens_no_stopwords"])
        self.assertEqual(hasil["processed_text"], " ".join(hasil["tokens_stemmed"]))

    def test_teks_kosong(self):
        self.assertEqual(preprocess_text("http://x.com @user #"), "")

    def test_reusable(self):
        teks = "This is not good"
        self.assertEqual(preprocess_text(teks), preprocess_text(teks))

    def test_dataset(self):
        df = load_data(ROOT / "train_tweet.csv")
        hasil, laporan = preprocess_dataset(df)

        self.assertEqual(laporan["jumlah_awal"], 31950)
        self.assertEqual(laporan["missing_dibuang"], 1)
        self.assertEqual(laporan["duplikat_dibuang"], 2493)
        self.assertEqual(laporan["jumlah_akhir"], 29456)
        self.assertEqual(laporan["distribusi_label_akhir"], {0: 27463, 1: 1993})
        self.assertEqual(laporan["teks_kosong_setelah_preprocessing"], 35)
        self.assertEqual(laporan["duplikat_akhir"], 0)
        self.assertEqual(sum(laporan["missing_values_akhir"].values()), 0)

        self.assertEqual(len(hasil), 29456)
        for kolom in (
            "tweet",
            "text_original",
            "clean_text",
            "tokens",
            "tokens_no_stopwords",
            "tokens_stemmed",
            "processed_text",
            "teks_kosong",
        ):
            self.assertIn(kolom, hasil.columns)
        self.assertTrue((hasil["tweet"] == hasil["text_original"]).all())

    def test_kolom_tidak_ada(self):
        with self.assertRaises(ValueError):
            preprocess_dataset(load_data(ROOT / "train_tweet.csv"), kolom_teks="teks")


if __name__ == "__main__":
    unittest.main(verbosity=2)
