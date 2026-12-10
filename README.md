# PROJECT IMPLEMENTATION PROMPT — TWITTER SENTIMENT ANALYSIS

## ROLE

Bertindak sebagai Senior Machine Learning Engineer, Data Scientist, dan Python Developer.

Saya ingin mengembangkan proyek **Twitter Sentiment Analysis menggunakan Machine Learning** berdasarkan jurnal penelitian:

"Social Media Sentiment Analysis Using Twitter Dataset" (IEEE, 2024).

Implementasi harus mengikuti delapan tahapan utama pada workflow:

1. Data Acquisition
2. Data Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Model Training & Optimization
6. Model Evaluation
7. Deployment
8. Monitoring & Maintenance

Tugas utama kamu adalah membantu mengimplementasikan keseluruhan pipeline machine learning secara terstruktur, reproducible, mudah dipahami, dan terdokumentasi dengan baik.

---

# A. PROJECT CONTEXT

## Dataset

Gunakan dataset Twitter Sentiment Analysis dari Kaggle.

File utama:
- `train_tweet.csv`

Kolom dataset:
- `id`: ID tweet.
- `label`: label sentimen.
- `tweet`: teks tweet.

Label:
- `0` = Positive
- `1` = Negative

Dataset yang sedang saya gunakan memiliki distribusi awal setelah preprocessing dan penghapusan duplikat:

- Positive: 27.463
- Negative: 1.993
- Total: 29.456

Dataset mengalami class imbalance sehingga hal ini harus diperhatikan pada tahap training dan evaluasi.

Jangan mengubah definisi label atau membuat label baru tanpa alasan metodologis yang jelas.

## Research Reference

Jurnal menggunakan pendekatan:
- Data preprocessing.
- Exploratory Data Analysis.
- Tokenization.
- Stopword removal.
- Stemming.
- Bag of Words.
- Train-validation split.
- Standardization.
- Random Forest.
- Logistic Regression.
- Decision Tree.

Gunakan jurnal sebagai referensi metodologi, tetapi jangan mengklaim hasil eksperimen proyek ini sama dengan hasil jurnal.

---

# B. MAIN OBJECTIVE

Bangun sistem analisis sentimen Twitter yang mampu:

1. Memproses teks tweet.
2. Menganalisis karakteristik dataset.
3. Mengubah teks menjadi fitur numerik.
4. Melatih beberapa model machine learning.
5. Membandingkan performa setiap model.
6. Menentukan model terbaik berdasarkan evaluasi yang sesuai.
7. Menyimpan model agar dapat digunakan kembali.
8. Menyediakan sistem prediksi sentimen untuk teks baru.
9. Mendokumentasikan seluruh proses pada README.md.

---

# C. IMPLEMENTATION WORKFLOW

## STEP 1 — DATA ACQUISITION

Implementasikan proses pengambilan dan pemuatan dataset.

Persyaratan:

- Membaca dataset CSV menggunakan Pandas.
- Memastikan kolom `id`, `label`, dan `tweet` tersedia.
- Memeriksa ukuran dataset.
- Memeriksa tipe data setiap kolom.
- Memeriksa missing values.
- Memeriksa distribusi label awal.
- Menampilkan beberapa contoh tweet.

Pastikan dataset dapat dibaca dengan encoding yang sesuai.

Jika dataset sudah tersedia secara lokal, gunakan dataset tersebut dan jangan mengunduh ulang tanpa kebutuhan.

Output:
- Dataset berhasil dimuat.
- Informasi dataset.
- Statistik awal dataset.

## STEP 2 — DATA PREPROCESSING

Implementasikan preprocessing teks secara bertahap.

Teknik yang digunakan:

1. Missing value handling.
2. Duplicate removal.
3. Case folding.
4. URL removal.
5. Mention removal.
6. Hashtag symbol removal dengan tetap mempertahankan kata hashtag.
7. Special character removal.
8. Tokenization.
9. Stopword removal.
10. Stemming.

Ketentuan:

- Gunakan bahasa Inggris karena mayoritas dataset menggunakan tweet bahasa Inggris.
- Gunakan NLTK untuk tokenization, stopword removal, dan Porter Stemmer.
- Pertahankan kata negasi seperti `not`, `no`, `nor`, dan `never` ketika menghapus stopword.
- Jangan menghapus kata hanya karena kata tersebut bukan kata sentimen.
- Simpan teks asli agar dapat dibandingkan dengan teks hasil preprocessing.
- Buat fungsi preprocessing yang reusable.
- Tangani tweet kosong setelah preprocessing.
- Periksa kembali missing values dan duplicate records.

Hindari data leakage.

Seluruh proses preprocessing harus dapat digunakan kembali ketika melakukan prediksi pada tweet baru.

Output:
- Teks asli.
- Teks hasil preprocessing.
- Token hasil tokenization.
- Token setelah stopword removal.
- Token hasil stemming.

## STEP 3 — EXPLORATORY DATA ANALYSIS (EDA)

Lakukan analisis eksplorasi data berdasarkan jurnal.

### 3.1 Sentiment Distribution

- Hitung jumlah sentimen positif dan negatif.
- Hitung persentase masing-masing kelas.
- Buat visualisasi count plot atau bar chart.
- Identifikasi class imbalance.

### 3.2 Tweet Length Analysis

- Hitung panjang setiap tweet.
- Hitung mean, median, minimum, maksimum, dan standar deviasi.
- Buat histogram distribusi panjang tweet.

### 3.3 Most Frequent Words

- Hitung 30 kata yang paling sering muncul.
- Buat visualisasi top 30 frequent words.

### 3.4 Hashtag Analysis

- Identifikasi hashtag yang muncul pada tweet asli.
- Hitung 20 hashtag paling sering muncul.
- Buat visualisasi frekuensi hashtag.

Catatan: hashtag harus dianalisis dari teks asli atau representasi sebelum simbol `#` dihapus.

### 3.5 Word Cloud

Buat:
- Word cloud seluruh tweet.
- Word cloud sentimen positif.
- Word cloud sentimen negatif.

Gunakan visualisasi yang jelas dan berikan judul yang sesuai.

Output:
- Statistik EDA.
- Grafik distribusi sentimen.
- Histogram panjang tweet.
- Grafik frekuensi kata.
- Grafik frekuensi hashtag.
- Word cloud.

## STEP 4 — FEATURE ENGINEERING

Ubah teks menjadi representasi numerik yang dapat dipahami algoritma machine learning. Proyek ini menggunakan Bag of Words (BoW) sebagai metode feature engineering.

### 4.1 Bag of Words

Gunakan `CountVectorizer` dari Scikit-learn.

Pertimbangkan:
- Vocabulary.
- Maximum features.
- N-gram.
- Sparse matrix.

Pastikan vocabulary dan vectorizer hanya di-fit menggunakan data training untuk menghindari data leakage. Perbandingan eksperimen dilakukan antar-model machine learning menggunakan fitur BoW yang sama.

## STEP 5 — MODEL TRAINING & OPTIMIZATION

Gunakan empat algoritma utama berdasarkan jurnal:

1. Random Forest Classifier.
2. Logistic Regression.
3. Decision Tree Classifier.

Persyaratan:

- Pisahkan dataset menjadi training dan validation menggunakan `train_test_split`.
- Gunakan stratified splitting untuk menjaga proporsi kelas.
- Gunakan `random_state` agar eksperimen reproducible.
- Gunakan Pipeline Scikit-learn untuk menghindari data leakage.
- Terapkan class imbalance handling jika diperlukan.
- Pertimbangkan `class_weight='balanced'` untuk model yang mendukungnya.
- Lakukan hyperparameter tuning secara terukur.
- Gunakan GridSearchCV atau RandomizedSearchCV jika relevan.
- Bandingkan model menggunakan representasi fitur yang sama sebelum menyimpulkan model terbaik.

Jangan melakukan oversampling sebelum pembagian training-validation.

Jangan mengasumsikan Random Forest pasti menjadi model terbaik.

Output:
- Model yang berhasil dilatih.
- Parameter model.
- Training score.
- Validation score.
- Hasil tuning.

## STEP 6 — MODEL EVALUATION

Evaluasi semua model menggunakan:

1. Accuracy.
2. Precision.
3. Recall.
4. F1-score.
5. Confusion Matrix.
6. Classification Report.

Perhatikan bahwa dataset mengalami class imbalance.

Oleh karena itu:
- Jangan hanya menentukan model terbaik berdasarkan accuracy.
- Prioritaskan analisis precision, recall, dan F1-score.
- Jelaskan kemampuan model mengenali sentimen negatif.
- Bandingkan performa semua model.
- Buat tabel perbandingan.
- Buat visualisasi perbandingan model.

Jika memungkinkan, gunakan cross-validation pada data training.

Simpan hasil evaluasi secara terstruktur.

Pilih model terbaik berdasarkan metrik yang relevan dengan tujuan klasifikasi sentimen.

## STEP 7 — DEPLOYMENT

Buat sistem prediksi menggunakan model terbaik.

Persyaratan:

- Simpan model menggunakan Joblib.
- Simpan vectorizer atau embedding model yang diperlukan.
- Simpan konfigurasi preprocessing.
- Buat fungsi prediksi tweet baru.
- Pastikan preprocessing pada data prediksi sama dengan preprocessing saat training.
- Hasil prediksi harus berupa:
  - Positive
  - Negative
- Tampilkan probabilitas prediksi jika model mendukungnya.

Buat API sederhana menggunakan FastAPI.

Endpoint minimal:

`GET /health`

Untuk mengecek status API.

`POST /predict`

Untuk menerima teks tweet dan menghasilkan prediksi sentimen.

Contoh request:

{
  "text": "I really love this product"
}

Contoh response:

{
  "text": "I really love this product",
  "sentiment": "Positive",
  "label": 0
}

Tangani input kosong dan error dengan baik.

## STEP 8 — MONITORING & MAINTENANCE

Buat rancangan monitoring model.

Fitur yang perlu dipertimbangkan:

- Pencatatan jumlah prediksi.
- Pencatatan hasil prediksi.
- Monitoring distribusi prediksi positif dan negatif.
- Pencatatan waktu prediksi.
- Monitoring perubahan karakteristik teks.
- Evaluasi ulang ketika tersedia data berlabel baru.
- Dokumentasi versi model.

Jangan mengklaim model memiliki monitoring real-time apabila fitur tersebut belum diimplementasikan.

Buat pemisahan antara fitur yang sudah berjalan dan rencana pengembangan.

---

# D. PROJECT STRUCTURE

Sebelum membuat struktur folder baru, periksa struktur project yang sudah ada.

Jangan menghapus atau menimpa file pengguna.

Jika belum tersedia struktur project, gunakan struktur yang disarankan berikut:

twitter-sentiment-analysis/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_acquisition.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training.ipynb
│   └── 06_model_evaluation.ipynb
│
├── src/
│   ├── data/
│   │   └── load_data.py
│   ├── preprocessing/
│   │   └── text_preprocessing.py
│   ├── features/
│   │   └── feature_extraction.py
│   ├── models/
│   │   ├── train.py
│   │   └── evaluate.py
│   ├── deployment/
│   │   └── api.py
│   └── monitoring/
│       └── monitor.py
│
├── artifacts/
│   ├── models/
│   └── vectorizers/
│
├── reports/
│   ├── figures/
│   └── evaluation/
│
├── tests/
│
├── requirements.txt
├── .gitignore
├── README.md
└── main.py

Struktur ini merupakan rekomendasi. Sesuaikan dengan project yang sudah ada.

Jangan membuat seluruh file kosong hanya untuk memenuhi struktur.

---

# E. README.md REQUIREMENTS

Buat README.md yang profesional, lengkap, dan mudah dipahami.

Gunakan bahasa Indonesia dengan istilah teknis bahasa Inggris jika diperlukan.

README harus memiliki bagian berikut:

1. Project Title.
2. Project Description.
3. Research Background.
4. Research Objectives.
5. Dataset Description.
6. Label Information.
7. Project Workflow.
8. Methodology.
9. Data Preprocessing.
10. Exploratory Data Analysis.
11. Feature Engineering.
12. Machine Learning Algorithms.
13. Model Training.
14. Model Evaluation.
15. Deployment.
16. Monitoring & Maintenance.
17. Project Structure.
18. Technology Stack.
19. Installation Guide.
20. How to Run.
21. API Documentation.
22. Experimental Results.
23. Limitations.
24. Future Development.
25. References.

Untuk setiap tahapan, jelaskan:
- Tujuan.
- Metode yang digunakan.
- Library yang digunakan.
- Proses implementasi.
- Output yang dihasilkan.

Tambahkan gambar atau grafik hasil eksperimen dari folder `reports/figures/` apabila tersedia.

Tambahkan tabel hasil evaluasi model berdasarkan hasil eksperimen aktual.

Jangan membuat angka akurasi, precision, recall, atau F1-score fiktif.

Jika suatu tahapan belum diimplementasikan, tulis statusnya sebagai planned atau not implemented.

Tambahkan referensi jurnal yang menjadi dasar penelitian.

---

# F. TECHNOLOGY STACK

Gunakan teknologi berikut jika sesuai dengan project:

- Python.
- Pandas.
- NumPy.
- Matplotlib.
- Seaborn.
- NLTK.
- Gensim.
- Scikit-learn.
- WordCloud.
- Joblib.
- FastAPI.
- Uvicorn.

Gunakan versi library yang kompatibel dan catat dependensinya pada `requirements.txt`.

---

# G. CODING STANDARDS

Ikuti standar berikut:

1. Gunakan kode Python yang bersih dan modular.
2. Pisahkan preprocessing, feature engineering, training, evaluation, dan deployment.
3. Gunakan fungsi yang reusable.
4. Tambahkan komentar singkat dalam bahasa Indonesia.
5. Hindari duplikasi kode.
6. Tangani error dengan baik.
7. Gunakan random seed untuk reproducibility.
8. Hindari data leakage.
9. Jangan menghapus data asli.
10. Simpan hasil eksperimen secara terstruktur.
11. Pastikan setiap file dapat dijalankan.
12. Buat unit test untuk fungsi penting.

---

# H. IMPORTANT INSTRUCTIONS FOR OPENCODE

Jangan langsung mengimplementasikan seluruh sistem tanpa memeriksa project.

Ikuti urutan kerja berikut:

**PHASE 1 — PROJECT INSPECTION**
- Periksa seluruh struktur folder.
- Identifikasi bahasa pemrograman dan library yang sudah digunakan.
- Periksa dataset yang tersedia.
- Periksa file notebook atau kode yang sudah ada.
- Identifikasi tahapan yang sudah selesai dan belum selesai.

**PHASE 2 — IMPLEMENTATION PLANNING**
- Buat rencana implementasi.
- Jelaskan file yang akan dibuat atau diperbarui.
- Pastikan tidak ada file penting yang akan tertimpa.
- Jelaskan potensi masalah pada dataset.

**PHASE 3 — IMPLEMENTATION**
Implementasikan satu tahapan dalam satu waktu dengan urutan delapan tahapan di atas.

Setiap selesai satu tahapan:
- Jelaskan kode yang dibuat.
- Jalankan pengujian.
- Periksa hasilnya.
- Pastikan output sesuai harapan.
- Tunggu persetujuan sebelum melanjutkan ke tahapan berikutnya.

**PHASE 4 — DOCUMENTATION**
- Buat dan perbarui README.md.
- Dokumentasikan fitur yang benar-benar sudah diimplementasikan.
- Jangan menuliskan fitur yang belum dibuat seolah-olah sudah selesai.

**PHASE 5 — FINAL VALIDATION**
- Periksa seluruh kode.
- Jalankan test.
- Periksa dependensi.
- Pastikan model dapat dimuat kembali.
- Uji endpoint API jika deployment telah dibuat.
- Pastikan instruksi README dapat diikuti.

---

# I. FIRST ACTION

Mulai sekarang dengan melakukan **PHASE 1 — PROJECT INSPECTION**.

Jangan langsung membuat semua file.

Berikan laporan:
1. Struktur project saat ini.
2. Dataset yang ditemukan.
3. Library yang sudah terpasang.
4. Tahapan workflow yang sudah tersedia.
5. Tahapan yang belum tersedia.
6. Rekomendasi implementasi berikutnya.

Setelah laporan diberikan, tunggu persetujuan saya sebelum mengubah atau membuat file.

Tujuan akhirnya adalah menghasilkan proyek Twitter Sentiment Analysis yang berjalan dengan baik, dapat diuji, reproducible, dan memiliki dokumentasi README.md yang sesuai dengan implementasi sebenarnya.

---

# J. IMPLEMENTATION CHECKLIST

Checklist berikut mencatat **status aktual** implementasi, bukan rencana yang belum dijalankan.

- `[x]` = sudah diimplementasikan dan diverifikasi.
- `[ ]` = belum diimplementasikan (`planned`).

Terakhir diperbarui: Step 2 selesai.

## Step 1 — Data Acquisition `[x]`

- [x] Membaca `train_tweet.csv` dengan Pandas menggunakan delimiter `;`.
- [x] Mengambil hanya kolom `id`, `label`, dan `tweet` (membuang 34 kolom kosong).
- [x] Validasi keberadaan kolom wajib, tipe data, dan label yang dikenal.
- [x] Pemeriksaan ukuran dataset: 31.950 baris × 3 kolom.
- [x] Pemeriksaan missing values: 1 tweet kosong.
- [x] Distribusi label awal: `0` = 29.708 (92,98%), `1` = 2.242 (7,02%).
- [x] Perbaikan encoding mojibake (UTF-8 yang tersimpan sebagai latin-1).
- [x] Loader reusable di `src/data/load_data.py` + fungsi ringkasan dataset.
- [x] Notebook `notebooks/01_data_acquisition.ipynb`.
- [x] Unit test `tests/test_load_data.py` (12 test lulus).

## Step 2 — Data Preprocessing `[x]`

- [x] Missing value handling (1 baris dibuang) dan penghapusan duplikat tweet (2.493 baris).
- [x] Case folding.
- [x] URL removal dan mention removal.
- [x] Hashtag symbol removal dengan kata hashtag tetap dipertahankan; hashtag berdekatan dipisah (`#love#happy` → `love happy`).
- [x] Normalisasi kontraksi dan slang (`don't`/`dont` → `do not`, `u` → `you`, `bihday` → `birthday`).
- [x] Penghapusan entitas HTML `&amp`, `&gt`, `&lt` dan normalisasi huruf berulang (`soooo` → `soo`).
- [x] Special character removal.
- [x] Tokenization menggunakan NLTK `word_tokenize`.
- [x] Stopword removal bahasa Inggris dengan negasi (`not`, `no`, `nor`, `never`) dipertahankan.
- [x] Stemming menggunakan Porter Stemmer.
- [x] Fungsi preprocessing reusable untuk data latih dan prediksi tweet baru.
- [x] 85 tweet yang menjadi kosong ditandai `teks_kosong=True`, tidak dihapus, sehingga total tetap 29.456 (Positive 27.463, Negative 1.993).
- [x] Dataset hasil preprocessing disimpan di `data/processed/train_processed.csv`, termasuk kolom token sebagai JSON array yang dibaca dengan `parse_tokens`.
- [x] Duplikat `processed_text` (1.466 baris) dicatat di laporan sebagai `duplikat_teks_terproses`, tidak dibuang.
- [x] Notebook `notebooks/02_data_preprocessing.ipynb` dan unit test (28 test lulus).

## Step 3 — Exploratory Data Analysis `[x]`

- [x] Distribusi sentimen: jumlah, persentase, dan count plot.
- [x] Analisis panjang tweet: mean, median, min, max, std, dan histogram.
- [x] 30 kata paling sering muncul beserta visualisasi.
- [x] 20 hashtag paling sering muncul dari teks asli beserta visualisasi.
- [x] Word cloud: seluruh tweet, Positive, dan Negative.
- [x] Notebook `03_eda.ipynb`.

## Step 4 — Feature Engineering `[ ]`

- [ ] Bag of Words dengan `CountVectorizer` (vocabulary, max features, n-gram).
- [ ] Vectorizer di-fit hanya pada data training (tanpa data leakage).
- [ ] Fitur BoW digunakan secara konsisten untuk membandingkan model machine learning.
- [ ] Notebook `04_feature_engineering.ipynb`.

## Step 5 — Model Training & Optimization `[ ]`

- [ ] Stratified train-validation split dengan `random_state`.
- [ ] Pipeline Scikit-learn untuk mencegah data leakage.
- [ ] Random Forest, Logistic Regression, Decision Tree, dan SVC.
- [ ] Penanganan class imbalance (`class_weight='balanced'` jika didukung).
- [ ] Hyperparameter tuning dengan GridSearchCV atau RandomizedSearchCV.
- [ ] Notebook `05_model_training.ipynb`.

## Step 6 — Model Evaluation `[ ]`

- [ ] Accuracy, precision, recall, dan F1-score untuk semua model.
- [ ] Confusion matrix dan classification report.
- [ ] Tabel dan visualisasi perbandingan model.
- [ ] Cross-validation pada data training jika memungkinkan.
- [ ] Pemilihan model terbaik berdasarkan metrik yang relevan (bukan accuracy saja).
- [ ] Notebook `06_model_evaluation.ipynb` dan hasil evaluasi tersimpan di `reports/evaluation/`.

## Step 7 — Deployment `[ ]`

- [ ] Simpan model, vectorizer, dan konfigurasi preprocessing dengan Joblib.
- [ ] Fungsi prediksi tweet baru dengan preprocessing yang identik dengan training.
- [ ] Output prediksi `Positive` / `Negative` beserta probabilitas jika didukung.
- [ ] API FastAPI: `GET /health` dan `POST /predict`.
- [ ] Penanganan input kosong dan error.

## Step 8 — Monitoring & Maintenance `[ ]`

- [ ] Pencatatan jumlah prediksi, hasil prediksi, dan waktu prediksi.
- [ ] Monitoring distribusi prediksi Positive/Negative.
- [ ] Monitoring perubahan karakteristik teks.
- [ ] Evaluasi ulang ketika data berlabel baru tersedia.
- [ ] Dokumentasi versi model dan pemisahan fitur berjalan vs rencana.

## Dokumentasi & Validasi Akhir `[ ]`

- [ ] Lengkapi README sesuai implementasi aktual (tujuan, metode, library, output).
- [ ] Tambahkan tabel hasil evaluasi aktual dan grafik dari `reports/figures/`.
- [ ] Jalankan seluruh unit test dan periksa dependensi di `requirements.txt`.
- [ ] Uji model dapat dimuat kembali dan endpoint API berfungsi.

## Cara Menjalankan

Backend (dari root repository):

```powershell
python -m uvicorn src.deployment.api:app --host 127.0.0.1 --port 8000
```

Frontend development (dari folder `frontend`):

```powershell
npm run build
```

---

## Menjalankan Test

Semua perintah di bawah dijalankan **dari root repository**. Pastikan dependensi sudah terpasang terlebih dahulu:

```powershell
pip install -r requirements.txt
```

`pytest` sudah termasuk di `requirements.txt`, sehingga tidak perlu instalasi terpisah.

### 1. Unit test folder `tests/`

Menjalankan seluruh unit test sekaligus:

```powershell
python -m pytest tests/
```

Menjalankan satu file test tertentu:

```powershell
python -m pytest tests/test_load_data.py
python -m pytest tests/test_text_preprocessing.py
python -m pytest tests/test_feature_extraction.py
python -m pytest tests/test_api.py
```

Penjelasan:

- `tests/` berisi empat file unit test utama.
- `test_load_data.py`, `test_text_preprocessing.py`, dan `test_feature_extraction.py` ditulis dengan `unittest` tetapi tetap dapat dijalankan lewat `pytest` (atau langsung dengan `python tests/test_xxx.py`).
- `test_api.py` menggunakan `pytest` dan `TestClient` FastAPI, sehingga **tidak perlu** menjalankan server Uvicorn terlebih dahulu.
- Sebagian test API membutuhkan build frontend di `frontend/dist`. Jika belum dibangun, test tersebut otomatis di-*skip* (bukan gagal). Jalankan `npm run build` di folder `frontend` jika ingin menjalankan semuanya.

### 2. Test input preprocessing (manual)

```powershell
python -X utf8 test_preprocessing_input.py
```

> Catatan Windows: flag `-X utf8` diperlukan agar emoji pada contoh tweet tidak memicu `UnicodeEncodeError` di konsol Windows (cp1252). Di Linux/macOS, `python test_preprocessing_input.py` sudah cukup.

Penjelasan:

- Script manual di root repository untuk memeriksa hasil `preprocess_text(..., return_steps=True)`.
- Menguji 8 contoh tweet yang mencakup mention `@user`, hashtag `#Amazing`, URL, emoji, kontraksi (`don't`), dan tanda baca.
- Untuk setiap kasus, script mencetak tiap tahap preprocessing: `Clean Text`, `Tokens`, `Without Stopword`, `Stemmed`, dan `Processed Text`.
- Script ini bersifat inspeksi visual (mencetak hasil ke terminal), bukan pengujian otomatis dengan `assert`. Untuk validasi otomatis, gunakan unit test di `tests/test_text_preprocessing.py`.

### 3. Test predictor manual

```powershell
python test_predictor_manual.py
```

Penjelasan:

- Script manual di root repository untuk menguji fungsi prediksi pada `src/deployment/predictor.py`.
- Menampilkan informasi model: langkah pipeline, kelas yang dikenali, serta parameter classifier.
- Memprediksi 10 tweet uji (positif dan negatif) dan mencetak `Processed`, `Prediction`, serta probabilitas `Positive` dan `Negative`.
- **Prasyarat:** model dan vectorizer harus sudah tersimpan di `artifacts/` (hasil dari tahap model training/deployment). Jika artifact belum ada, script akan gagal saat memuat model.
