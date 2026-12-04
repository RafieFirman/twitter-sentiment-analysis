"""Unit test untuk fungsi pada src/features/feature_extraction.py."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.feature_extraction import (  # noqa: E402
    extract_bow_features,
    extract_tfidf_features,
    get_feature_summary,
    prepare_feature_data,
)


def buat_dataset_dummy():
    """Membuat dataset kecil dengan dua kelas dan beberapa teks duplikat."""
    rows = []

    for i in range(12):
        rows.append({"processed_text": f"positive sample token{i} bright", "label": 0})

    for i in range(10):
        rows.append({"processed_text": f"negative sample token{i} dark", "label": 1})


    rows.append({"processed_text": "positive sample token0 bright", "label": 0})
    rows.append({"processed_text": "negative sample token0 dark", "label": 1})

    rows.append({"processed_text": "ambiguous shared phrase", "label": 0})
    rows.append({"processed_text": "ambiguous shared phrase", "label": 1})

    rows.append({"processed_text": None, "label": 0})
    rows.append({"processed_text": "   ", "label": 1})

    return pd.DataFrame(rows)


class TestPrepareFeatureData(unittest.TestCase):
    def setUp(self):
        self.df = buat_dataset_dummy()

    def test_hasil_memiliki_key_yang_diharapkan(self):
        hasil = prepare_feature_data(self.df)

        self.assertEqual(
            set(hasil),
            {"X_train", "X_val", "y_train", "y_val", "metadata"},
        )
        self.assertGreater(len(hasil["X_train"]), 0)
        self.assertGreater(len(hasil["X_val"]), 0)

    def test_missing_dan_teks_kosong_dikeluarkan_secara_terpisah(self):
        hasil = prepare_feature_data(self.df)
        metadata = hasil["metadata"]

        self.assertEqual(metadata["missing_text"], 1)
        self.assertEqual(metadata["teks_kosong"], 1)
        self.assertEqual(metadata["jumlah_data_dikeluarkan"], 2)
        self.assertEqual(
            metadata["jumlah_data_valid"],
            metadata["jumlah_awal"] - 2,
        )

    def test_tidak_ada_processed_text_overlap(self):
        hasil = prepare_feature_data(self.df)
        metadata = hasil["metadata"]

        self.assertEqual(metadata["overlapping_processed_text"], 0)
        self.assertTrue(
            set(hasil["X_train"].unique()).isdisjoint(
                set(hasil["X_val"].unique())
            )
        )

    def test_duplikat_dan_konflik_label_dicatat(self):
        hasil = prepare_feature_data(self.df)
        metadata = hasil["metadata"]

        self.assertGreater(metadata["duplikat_processed_text"], 0)
        self.assertEqual(metadata["kelompok_dengan_label_berbeda"], 1)

    def test_kedua_kelas_terdapat_di_training_dan_validation(self):
        hasil = prepare_feature_data(self.df)

        self.assertEqual(set(hasil["y_train"].unique()), {0, 1})
        self.assertEqual(set(hasil["y_val"].unique()), {0, 1})

    def test_split_reproducible(self):
        hasil_pertama = prepare_feature_data(self.df, random_state=42)
        hasil_kedua = prepare_feature_data(self.df, random_state=42)

        pd.testing.assert_series_equal(
            hasil_pertama["X_train"], hasil_kedua["X_train"]
        )
        pd.testing.assert_series_equal(
            hasil_pertama["X_val"], hasil_kedua["X_val"]
        )
        pd.testing.assert_series_equal(
            hasil_pertama["y_train"], hasil_kedua["y_train"]
        )
        pd.testing.assert_series_equal(
            hasil_pertama["y_val"], hasil_kedua["y_val"]
        )

    def test_data_sumber_tidak_diubah(self):
        data_awal = self.df.copy(deep=True)
        prepare_feature_data(self.df)
        pd.testing.assert_frame_equal(self.df, data_awal)

    def test_input_bukan_dataframe(self):
        with self.assertRaises(TypeError):
            prepare_feature_data([{"processed_text": "text", "label": 0}])

    def test_kolom_tidak_ditemukan(self):
        with self.assertRaises(ValueError):
            prepare_feature_data(self.df, text_column="tweet_clean")

    def test_label_missing_atau_tidak_valid(self):
        df = self.df.copy()
        df.loc[0, "label"] = np.nan
        with self.assertRaises(ValueError):
            prepare_feature_data(df)

        df = self.df.copy()
        df.loc[0, "label"] = 2
        with self.assertRaises(ValueError):
            prepare_feature_data(df)

    def test_validation_size_tidak_valid(self):
        for nilai in (0, 1, -0.2, 1.2, 0.3):
            with self.subTest(validation_size=nilai):
                with self.assertRaises(ValueError):
                    prepare_feature_data(self.df, validation_size=nilai)

    def test_semua_teks_kosong(self):
        df = pd.DataFrame(
            {"processed_text": [None, "", "   "], "label": [0, 1, 0]}
        )
        with self.assertRaises(ValueError):
            prepare_feature_data(df)


class TestBagOfWords(unittest.TestCase):
    def setUp(self):
        self.X_train = [
            "apple apple banana",
            "banana cherry",
        ]
        self.X_val = ["dragon apple"]

    def test_bow_menghasilkan_sparse_matrix(self):
        hasil = extract_bow_features(
            self.X_train,
            self.X_val,
            max_features=None,
            ngram_range=(1, 1),
            min_df=1,
            max_df=1.0,
        )

        self.assertTrue(issparse(hasil["X_train"]))
        self.assertTrue(issparse(hasil["X_val"]))
        self.assertEqual(hasil["X_train"].shape[0], 2)
        self.assertEqual(hasil["X_val"].shape[0], 1)
        self.assertEqual(hasil["X_train"].shape[1], hasil["X_val"].shape[1])

    def test_vocabulary_bow_hanya_dipelajari_dari_training(self):
        hasil = extract_bow_features(
            self.X_train,
            self.X_val,
            max_features=None,
            ngram_range=(1, 1),
            min_df=1,
            max_df=1.0,
        )

        vocabulary = set(hasil["vocabulary"])
        self.assertEqual(vocabulary, {"apple", "banana", "cherry"})
        self.assertNotIn("dragon", vocabulary)

    def test_bow_menghitung_frekuensi_term(self):
        hasil = extract_bow_features(
            self.X_train,
            self.X_val,
            max_features=None,
            ngram_range=(1, 1),
            min_df=1,
            max_df=1.0,
        )

        index_apple = hasil["vectorizer"].vocabulary_["apple"]
        self.assertEqual(hasil["X_train"][0, index_apple], 2)
        self.assertTrue(np.issubdtype(hasil["X_train"].dtype, np.integer))

    def test_input_dokumen_kosong_ditolak(self):
        with self.assertRaises(ValueError):
            extract_bow_features(
                ["apple banana", ""],
                ["apple"],
                min_df=1,
                max_df=1.0,
            )

    def test_vocabulary_kosong_memberikan_error(self):
        with self.assertRaises(ValueError):
            extract_bow_features(
                ["!!! ???", "... !!!"],
                ["apple"],
                min_df=1,
                max_df=1.0,
            )


class TestTfidf(unittest.TestCase):
    def setUp(self):
        self.X_train = [
            "apple apple banana",
            "banana cherry",
        ]
        self.X_val = ["dragon apple"]

    def test_tfidf_menghasilkan_sparse_matrix_float(self):
        hasil = extract_tfidf_features(
            self.X_train,
            self.X_val,
            max_features=None,
            ngram_range=(1, 1),
            min_df=1,
            max_df=1.0,
        )

        self.assertTrue(issparse(hasil["X_train"]))
        self.assertTrue(issparse(hasil["X_val"]))
        self.assertTrue(np.issubdtype(hasil["X_train"].dtype, np.floating))
        self.assertEqual(hasil["X_train"].shape[1], hasil["X_val"].shape[1])

    def test_vocabulary_tfidf_hanya_dipelajari_dari_training(self):
        hasil = extract_tfidf_features(
            self.X_train,
            self.X_val,
            max_features=None,
            ngram_range=(1, 1),
            min_df=1,
            max_df=1.0,
        )

        vocabulary = set(hasil["vocabulary"])
        self.assertEqual(vocabulary, {"apple", "banana", "cherry"})
        self.assertNotIn("dragon", vocabulary)

    def test_idf_dihitung_dari_training(self):
        hasil = extract_tfidf_features(
            self.X_train,
            self.X_val,
            max_features=None,
            ngram_range=(1, 1),
            min_df=1,
            max_df=1.0,
        )

        vectorizer = hasil["vectorizer"]
        idf = dict(zip(vectorizer.get_feature_names_out(), vectorizer.idf_))

        # Banana muncul pada kedua dokumen training sehingga IDF-nya lebih rendah.
        self.assertLess(idf["banana"], idf["apple"])
        self.assertNotIn("dragon", idf)

    def test_input_dokumen_tidak_valid_ditolak(self):
        with self.assertRaises(TypeError):
            extract_tfidf_features(
                "apple banana",
                ["apple"],
                min_df=1,
                max_df=1.0,
            )


class TestFeatureSummary(unittest.TestCase):
    def test_ringkasan_sparse_matrix(self):
        bow = extract_bow_features(
            ["apple apple banana", "banana cherry"],
            ["dragon apple"],
            max_features=None,
            ngram_range=(1, 1),
            min_df=1,
            max_df=1.0,
        )

        ringkasan = get_feature_summary(
            bow["X_train"],
            bow["X_val"],
            method="Bag of Words",
        )

        self.assertEqual(len(ringkasan), 2)
        self.assertEqual(
            ringkasan["Dataset"].tolist(),
            ["Training", "Validation"],
        )
        self.assertEqual(ringkasan.loc[0, "Jumlah Dokumen"], 2)
        self.assertEqual(ringkasan.loc[0, "Jumlah Fitur"], 3)
        self.assertGreater(ringkasan.loc[0, "Memory (MB)"], 0)
        self.assertAlmostEqual(ringkasan.loc[0, "Density (%)"], 66.6667, places=4)
        self.assertAlmostEqual(ringkasan.loc[0, "Sparsity (%)"], 33.3333, places=4)

    def test_ringkasan_menolak_dense_matrix(self):
        with self.assertRaises(TypeError):
            get_feature_summary(
                np.array([[1, 0], [0, 1]]),
                np.array([[1, 0]]),
                method="BoW",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
