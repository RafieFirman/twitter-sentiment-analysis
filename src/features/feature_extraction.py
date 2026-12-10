"""Modul Feature Engineering untuk Twitter Sentiment Analysis. """

import math

import pandas as pd
from scipy.sparse import issparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import StratifiedGroupKFold


def prepare_feature_data(
    df,
    text_column="processed_text",
    label_column="label",
    validation_size=0.2,
    random_state=42,
):
    """Validasi dataset dan membaginya menjadi training dan validation."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input harus berupa Pandas DataFrame.")

    required_columns = [text_column, label_column]
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Kolom tidak ditemukan: {missing_columns}")

    if not isinstance(validation_size, (int, float)) or not 0 < validation_size < 1:
        raise ValueError("validation_size harus berada di antara 0 dan 1.")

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

    data[label_column] = pd.to_numeric(data[label_column], errors="coerce")
    if data[label_column].isna().any():
        raise ValueError("Kolom label mengandung missing value atau nilai tidak valid.")

    label_valid = {0, 1}
    label_ditemukan = set(data[label_column].unique())
    if not label_ditemukan.issubset(label_valid):
        raise ValueError(f"Label tidak dikenal: {label_ditemukan - label_valid}")

    text_missing = data[text_column].isna()
    text_values = data[text_column].fillna("").astype(str).str.strip()
    text_empty = (~text_missing) & text_values.eq("")

    valid_mask = (~text_missing) & (~text_empty)
    data_valid = data.loc[valid_mask].copy().reset_index(drop=True)

    X = data_valid[text_column].astype(str)
    y = data_valid[label_column].astype(int)

    if data_valid.empty:
        raise ValueError("Tidak ada data dengan teks yang valid untuk feature engineering.")

    groups_per_class = data_valid.groupby(label_column)[text_column].nunique()
    if len(groups_per_class) != len(label_valid) or groups_per_class.min() < n_splits:
        raise ValueError(
            "Jumlah group teks pada setiap kelas tidak mencukupi "
            f"untuk StratifiedGroupKFold dengan n_splits={n_splits}."
        )

    ringkasan_label = (
        data_valid.groupby(text_column)[label_column]
        .agg(
            jumlah_data="size",
            jumlah_label_berbeda="nunique"
        )
    )

    teks_konflik = ringkasan_label[
        ringkasan_label["jumlah_label_berbeda"] > 1
    ].index

    detail_kelompok_label_berbeda = []

    for teks in teks_konflik:

        distribusi = (
            data_valid.loc[
                data_valid[text_column] == teks,
                label_column
            ]
            .value_counts()
            .sort_index()
        )

        detail_kelompok_label_berbeda.append({
            "processed_text": teks,
            "jumlah_data": int(distribusi.sum()),
            "distribusi_label": {
                int(label): int(jumlah)
                for label, jumlah in distribusi.items()
            }
        })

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

    overlapping_texts = set(X_train.unique()) & set(X_val.unique())

    metadata = {
        "jumlah_awal": jumlah_awal,
        "jumlah_data_valid": len(X),
        "missing_text": int(text_missing.sum()),
        "teks_kosong": int(text_empty.sum()),
        "jumlah_data_dikeluarkan": jumlah_awal - len(X),
        "jumlah_unique_text": int(X.nunique()),
        "duplikat_processed_text": int(len(X) - X.nunique()),
        "kelompok_dengan_label_berbeda": len(detail_kelompok_label_berbeda),
        "baris_pada_kelompok_label_berbeda": sum(
            item["jumlah_data"]
            for item in detail_kelompok_label_berbeda
        ),
        "detail_kelompok_label_berbeda": detail_kelompok_label_berbeda,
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
    """Memvalidasi kumpulan dokumen sebelum diproses vectorizer."""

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
    """Melakukan fitting vectorizer pada training dan transformasi validation."""

    X_train = _validate_documents(X_train, "X_train")
    X_val = _validate_documents(X_val, "X_val")

    try:
        X_train_features = vectorizer.fit_transform(X_train)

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
    """Mengekstraksi teks menggunakan metode Bag of Words."""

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

def get_feature_summary(
    X_train_features,
    X_val_features,
    method,
):
    """Menghasilkan ringkasan karakteristik sparse matrix hasil ekstraksi."""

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
