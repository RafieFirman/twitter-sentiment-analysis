"""Unit test untuk fungsi pada src/data/load_data.py."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.load_data import (  # noqa: E402
    COLUMNS,
    LABEL_NAMES,
    load_data,
    print_dataset_summary,
    summarize_data,
)

DATASET = ROOT / "train_tweet.csv"


class TestLoadData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_data(DATASET)

    def test_ukuran_dan_kolom(self):
        self.assertEqual(self.df.shape, (31950, 3))
        self.assertEqual(list(self.df.columns), COLUMNS)

    def test_tipe_data(self):
        self.assertEqual(str(self.df["id"].dtype), "Int64")
        self.assertEqual(str(self.df["label"].dtype), "Int64")

    def test_distribusi_label(self):
        self.assertEqual(
            {int(k): int(v) for k, v in self.df["label"].value_counts().items()},
            {0: 29708, 1: 2242},
        )

    def test_missing_values(self):
        missing = self.df.isna().sum()
        self.assertEqual(int(missing["id"]), 0)
        self.assertEqual(int(missing["label"]), 0)
        self.assertEqual(int(missing["tweet"]), 1)

    def test_perbaikan_encoding(self):
        tweet = self.df.loc[self.df["id"] == 4, "tweet"].iloc[0]
        self.assertIn("\U0001f4f1", tweet)
        self.assertNotIn("ð", tweet)

    def test_flag_perbaikan_encoding(self):
        df_mentah = load_data(DATASET, perbaiki_mojibake=False)
        tweet = df_mentah.loc[df_mentah["id"] == 4, "tweet"].iloc[0]
        self.assertIn("ð", tweet)

    def test_ringkasan(self):
        ringkasan = summarize_data(self.df)
        self.assertEqual(ringkasan["jumlah_baris"], 31950)
        self.assertEqual(ringkasan["distribusi_label"], {0: 29708, 1: 2242})
        self.assertEqual(ringkasan["persentase_label"], {0: 92.98, 1: 7.02})
        self.assertEqual(set(ringkasan["tipe_data"]), set(COLUMNS))

    def test_cetak_ringkasan(self):
        self.assertEqual(
            print_dataset_summary(self.df, n_contoh=2), summarize_data(self.df)
        )

    def test_file_tidak_ditemukan(self):
        with self.assertRaises(FileNotFoundError):
            load_data(ROOT / "tidak_ada.csv")

    def test_label_tidak_valid(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "salah.csv"
            path.write_text("id;label;tweet\n1;2;contoh tweet\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_data(path)

    def test_kolom_kurang(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "kurang.csv"
            path.write_text("id;label\n1;0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_data(path)

    def test_nama_label(self):
        self.assertEqual(LABEL_NAMES, {0: "Positive", 1: "Negative"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
