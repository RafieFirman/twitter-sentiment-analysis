"""Modul Feature Engineering untuk Twitter Sentiment Analysis.

Modul ini menyediakan fungsi untuk menyiapkan dataset dan mengubah teks
hasil preprocessing menjadi representasi numerik menggunakan dua metode:

1. Bag of Words (BoW) dengan CountVectorizer.
2. Term Frequency-Inverse Document Frequency (TF-IDF) dengan TfidfVectorizer.

Catatan:
- Teks yang digunakan berasal dari kolom ``processed_text``.
- Label sentimen menggunakan nilai 0 (Positive) dan 1 (Negative).
- Pembagian data menggunakan StratifiedGroupKFold agar teks terproses
  yang identik tidak tersebar ke training dan validation.
- Vectorizer hanya di-fit menggunakan data training. Data validation
  hanya ditransformasikan menggunakan vocabulary dari data training.
- Hasil ekstraksi fitur disimpan sebagai sparse matrix untuk menghemat memori.
"""

import math

import pandas as pd
from scipy.sparse import issparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold


def prepare_feature_data(
    df,
    text_column="processed_text",
    label_column="label",
    validation_size=0.2,
    random_state=42,
):
    """Validasi dataset dan membaginya menjadi training dan validation.

    Pembagian dilakukan menggunakan StratifiedGroupKFold. Nilai teks pada
    ``text_column`` digunakan sebagai group sehingga teks hasil preprocessing
    yang identik selalu ditempatkan pada bagian dataset yang sama.

    Args:
        df (pandas.DataFrame): Dataset hasil preprocessing.
        text_column (str): Nama kolom teks yang akan diekstraksi fiturnya.
            Default menggunakan ``processed_text``.
        label_column (str): Nama kolom label sentimen. Default ``label``.
        validation_size (float): Proporsi validation yang ditargetkan.
            Nilai harus merupakan kebalikan bilangan bulat, misalnya 0.2,
            0.25, atau 0.5, karena pembagian menggunakan jumlah fold.
        random_state (int): Seed untuk menjaga hasil pembagian reproducible.

    Returns:
        dict: Berisi X_train, X_val, y_train, y_val, dan metadata pembagian.

    Raises:
        TypeError: Jika input bukan pandas DataFrame.
        ValueError: Jika kolom tidak tersedia, label tidak valid, data tidak
            mencukupi, atau jumlah group tidak cukup untuk stratifikasi.

    Notes:
        - Missing text dan teks kosong dikeluarkan dari eksperimen.
        - Data sumber tidak diubah karena proses dilakukan pada salinan.
        - Karena pembagian berbasis group, ukuran validation aktual dapat
          sedikit berbeda dari proporsi validation yang ditargetkan.
        - Group teks yang memiliki label berbeda tidak dihapus; jumlahnya
          dicatat pada metadata untuk pemeriksaan lebih lanjut.
    """

    # Validasi tipe input dan kolom yang diperlukan.
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input harus berupa Pandas DataFrame.")

    required_columns = [text_column, label_column]
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Kolom tidak ditemukan: {missing_columns}")

    if not isinstance(validation_size, (int, float)) or not 0 < validation_size < 1:
        raise ValueError("validation_size harus berada di antara 0 dan 1.")

    # StratifiedGroupKFold membagi data berdasarkan jumlah fold.
    n_splits = round(1 / validation_size)
    if n_splits < 2 or not math.isclose(
        1 / n_splits, validation_size, rel_tol=0, abs_tol=1e-9
    ):
        raise ValueError(
            "validation_size harus berupa kebalikan bilangan bulat, "
            "contoh: 0.2, 0.25, atau 0.5."
        )

    data = df[required_columns].copy()
    jumlah_awal = len(data)

    # Pastikan label dapat dibaca sebagai angka dan hanya berisi kelas 0/1.
    data[label_column] = pd.to_numeric(data[label_column], errors="coerce")
    if data[label_column].isna().any():
        raise ValueError("Kolom label mengandung missing value atau nilai tidak valid.")

    label_valid = {0, 1}
    label_ditemukan = set(data[label_column].unique())
    if not label_ditemukan.issubset(label_valid):
        raise ValueError(f"Label tidak dikenal: {label_ditemukan - label_valid}")

    # Bedakan missing value dari teks kosong agar laporan tidak menghitung ganda.
    text_missing = data[text_column].isna()
    text_values = data[text_column].fillna("").astype(str).str.strip()
    text_empty = (~text_missing) & text_values.eq("")

    # Keluarkan hanya baris yang tidak memiliki teks untuk ekstraksi fitur.
    valid_mask = (~text_missing) & (~text_empty)
    data_valid = data.loc[valid_mask].copy().reset_index(drop=True)

    X = data_valid[text_column].astype(str)
    y = data_valid[label_column].astype(int)

    if data_valid.empty:
        raise ValueError("Tidak ada data dengan teks yang valid untuk feature engineering.")

    # Setiap kelas perlu memiliki jumlah group yang cukup untuk pembagian.
    groups_per_class = data_valid.groupby(label_column)[text_column].nunique()
    if len(groups_per_class) != len(label_valid) or groups_per_class.min() < n_splits:
        raise ValueError(
            "Jumlah group teks pada setiap kelas tidak mencukupi "
            f"untuk StratifiedGroupKFold dengan n_splits={n_splits}."
        )

    # Catat teks yang memiliki lebih dari satu label tanpa menghapusnya.
    labels_per_text = data_valid.groupby(text_column)[label_column].nunique()
    conflicting_groups = int((labels_per_text > 1).sum())

    # Stratified group split: teks identik tidak boleh tersebar antarbagian.
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    train_indices, val_indices = next(splitter.split(X, y, groups=X))

    X_train = X.iloc[train_indices].reset_index(drop=True)
    X_val = X.iloc[val_indices].reset_index(drop=True)
    y_train = y.iloc[train_indices].reset_index(drop=True)
    y_val = y.iloc[val_indices].reset_index(drop=True)

    # Pemeriksaan akhir untuk memastikan tidak ada overlap teks antarbagian.
    overlapping_texts = set(X_train.unique()) & set(X_val.unique())

    metadata = {
        "jumlah_awal": jumlah_awal,
        "jumlah_data_valid": len(X),
        "missing_text": int(text_missing.sum()),
        "teks_kosong": int(text_empty.sum()),
        "jumlah_data_dikeluarkan": jumlah_awal - len(X),
        "jumlah_unique_text": int(X.nunique()),
        "duplikat_processed_text": int(len(X) - X.nunique()),
        "kelompok_dengan_label_berbeda": conflicting_groups,
        "jumlah_training": len(X_train),
        "jumlah_validation": len(X_val),
        "persentase_training": round(len(X_train) / len(X) * 100, 2),
        "persentase_validation": round(len(X_val) / len(X) * 100, 2),
        "validation_size_target": validation_size,
        "n_splits": n_splits,
        "random_state": random_state,
        "distribusi_training": {
            int(label): int(count)
            for label, count in y_train.value_counts().sort_index().items()
        },
        "distribusi_validation": {
            int(label): int(count)
            for label, count in y_val.value_counts().sort_index().items()
        },
        "overlapping_processed_text": len(overlapping_texts),
    }

    return {
        "X_train": X_train,
        "X_val": X_val,
        "y_train": y_train,
        "y_val": y_val,
        "metadata": metadata,
    }


def _validate_documents(documents, data_name):
    """Memvalidasi kumpulan dokumen sebelum diproses vectorizer.

    Args:
        documents: Kumpulan teks yang akan diubah menjadi fitur.
        data_name (str): Nama bagian data untuk pesan error.

    Returns:
        list[str]: Dokumen dalam bentuk list string.

    Raises:
        TypeError: Jika input bukan kumpulan teks.
        ValueError: Jika kumpulan kosong atau mengandung teks kosong.
    """

    if isinstance(documents, str):
        raise TypeError(f"{data_name} harus berupa kumpulan dokumen, bukan satu string.")

    try:
        documents = list(documents)
    except TypeError as exc:
        raise TypeError(f"{data_name} harus berupa kumpulan dokumen teks.") from exc

    if not documents:
        raise ValueError(f"{data_name} tidak boleh kosong.")

    for index, document in enumerate(documents):
        if not isinstance(document, str):
            raise TypeError(
                f"Dokumen ke-{index} pada {data_name} bukan string."
            )
        if not document.strip():
            raise ValueError(
                f"Dokumen ke-{index} pada {data_name} kosong. "
                "Pastikan teks kosong sudah dikeluarkan saat persiapan data."
            )

    return documents


def _extract_vectorizer_features(
    X_train,
    X_val,
    vectorizer,
    method_name,
):
    """Melakukan fitting vectorizer pada training dan transformasi validation.

    Fungsi internal ini digunakan oleh BoW dan TF-IDF agar proses ekstraksi
    mengikuti aturan yang sama dan mencegah vocabulary/IDF mempelajari data
    validation.

    Args:
        X_train: Dokumen training.
        X_val: Dokumen validation.
        vectorizer: Instance CountVectorizer atau TfidfVectorizer.
        method_name (str): Nama metode untuk pesan error.

    Returns:
        dict: Vectorizer, dua sparse matrix, dan daftar vocabulary.
    """

    X_train = _validate_documents(X_train, "X_train")
    X_val = _validate_documents(X_val, "X_val")

    try:
        # Vocabulary dan statistik fitur dipelajari hanya dari data training.
        X_train_features = vectorizer.fit_transform(X_train)

        # Validation hanya menggunakan vocabulary yang sudah dipelajari.
        X_val_features = vectorizer.transform(X_val)
    except ValueError as exc:
        raise ValueError(
            f"Ekstraksi {method_name} gagal. Periksa kembali teks training "
            "serta parameter min_df, max_df, dan max_features. "
            f"Detail: {exc}"
        ) from exc

    return {
        "vectorizer": vectorizer,
        "X_train": X_train_features,
        "X_val": X_val_features,
        "vocabulary": vectorizer.get_feature_names_out(),
    }


def extract_bow_features(
    X_train,
    X_val,
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    binary=False,
):
    """Mengekstraksi teks menggunakan metode Bag of Words.

    CountVectorizer membentuk vocabulary dan menghitung frekuensi kemunculan
    kata atau n-gram pada setiap dokumen.

    Args:
        X_train: Dokumen training hasil preprocessing.
        X_val: Dokumen validation hasil preprocessing.
        max_features (int | None): Batas maksimum jumlah fitur yang dipilih
            berdasarkan frekuensi term. Default 10000.
        ngram_range (tuple[int, int]): Rentang n-gram. Default (1, 2), yaitu
            unigram dan bigram.
        min_df (int | float): Abaikan term yang muncul pada dokumen lebih
            sedikit dari batas ini. Default 2.
        max_df (int | float): Abaikan term yang muncul pada proporsi dokumen
            melebihi batas ini. Default 0.95.
        binary (bool): Jika True, nilai fitur menunjukkan keberadaan term
            (0/1), bukan jumlah kemunculannya. Default False.

    Returns:
        dict: Vectorizer terlatih, sparse matrix training dan validation,
            serta daftar vocabulary.

    Notes:
        - Vectorizer hanya di-fit menggunakan X_train.
        - X_val hanya ditransformasikan menggunakan vocabulary training.
        - Hasil berupa sparse matrix dengan nilai frekuensi bilangan bulat.
        - lowercase=False karena case folding sudah dilakukan pada tahap
          Data Preprocessing.
    """

    vectorizer = CountVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        lowercase=False,
        binary=binary,
    )

    return _extract_vectorizer_features(
        X_train=X_train,
        X_val=X_val,
        vectorizer=vectorizer,
        method_name="Bag of Words",
    )


def extract_tfidf_features(
    X_train,
    X_val,
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    use_idf=True,
    smooth_idf=True,
    sublinear_tf=False,
    norm="l2",
):
    """Mengekstraksi teks menggunakan metode TF-IDF.

    TfidfVectorizer mengubah frekuensi term menjadi bobot TF-IDF. Bobot IDF
    dipelajari dari dokumen training, kemudian digunakan untuk mengubah
    dokumen training dan validation.

    Args:
        X_train: Dokumen training hasil preprocessing.
        X_val: Dokumen validation hasil preprocessing.
        max_features (int | None): Batas maksimum jumlah fitur. Default 10000.
        ngram_range (tuple[int, int]): Rentang n-gram. Default (1, 2).
        min_df (int | float): Batas minimum document frequency. Default 2.
        max_df (int | float): Batas maksimum document frequency. Default 0.95.
        use_idf (bool): Menggunakan inverse document frequency. Default True.
        smooth_idf (bool): Menambahkan smoothing pada perhitungan IDF.
            Default True.
        sublinear_tf (bool): Menggunakan skala TF logaritmik jika True.
            Default False.
        norm (str | None): Normalisasi hasil, umumnya ``l2`` atau ``l1``.
            Default ``l2``.

    Returns:
        dict: Vectorizer terlatih, sparse matrix training dan validation,
            serta daftar vocabulary.

    Notes:
        - Vocabulary dan nilai IDF hanya dipelajari dari X_train.
        - X_val hanya ditransformasikan menggunakan vocabulary dan IDF
          yang sudah dipelajari dari X_train.
        - Hasil berupa sparse matrix dengan bobot TF-IDF bertipe float.
        - lowercase=False karena case folding sudah dilakukan pada tahap
          Data Preprocessing.
    """

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        lowercase=False,
        use_idf=use_idf,
        smooth_idf=smooth_idf,
        sublinear_tf=sublinear_tf,
        norm=norm,
    )

    return _extract_vectorizer_features(
        X_train=X_train,
        X_val=X_val,
        vectorizer=vectorizer,
        method_name="TF-IDF",
    )


def get_feature_summary(
    X_train_features,
    X_val_features,
    method,
):
    """Menghasilkan ringkasan karakteristik sparse matrix hasil ekstraksi.

    Ringkasan mencakup jumlah dokumen, jumlah fitur, elemen non-zero,
    density, sparsity, dan estimasi penggunaan memori matriks.

    Args:
        X_train_features: Sparse matrix hasil ekstraksi data training.
        X_val_features: Sparse matrix hasil ekstraksi data validation.
        method (str): Nama metode, misalnya ``Bag of Words`` atau ``TF-IDF``.

    Returns:
        pandas.DataFrame: Tabel ringkasan untuk training dan validation.

    Raises:
        TypeError: Jika input bukan sparse matrix.

    Notes:
        - Matriks tidak diubah menjadi dense matrix.
        - Estimasi memori dihitung dari data, indices, dan indptr pada format
          CSR. Estimasi ini menggambarkan penyimpanan matriks, bukan seluruh
          memori yang digunakan proses Python.
    """

    matrices = {
        "Training": X_train_features,
        "Validation": X_val_features,
    }

    summaries = []

    for dataset_name, matrix in matrices.items():
        if not issparse(matrix):
            raise TypeError(
                f"{dataset_name} features harus berupa sparse matrix."
            )

        # CSR memudahkan penghitungan penggunaan memori secara konsisten.
        matrix_csr = matrix.tocsr(copy=False)
        jumlah_dokumen, jumlah_fitur = matrix_csr.shape
        total_elements = jumlah_dokumen * jumlah_fitur
        nonzero_elements = int(matrix_csr.nnz)

        density = (
            nonzero_elements / total_elements
            if total_elements > 0
            else 0.0
        )

        memory_bytes = (
            matrix_csr.data.nbytes
            + matrix_csr.indices.nbytes
            + matrix_csr.indptr.nbytes
        )

        summaries.append(
            {
                "Metode": method,
                "Dataset": dataset_name,
                "Jumlah Dokumen": jumlah_dokumen,
                "Jumlah Fitur": jumlah_fitur,
                "Non-zero Elements": nonzero_elements,
                "Density (%)": round(density * 100, 4),
                "Sparsity (%)": round((1 - density) * 100, 4),
                "Memory (MB)": round(memory_bytes / (1024 ** 2), 4),
            }
        )

    return pd.DataFrame(summaries)
