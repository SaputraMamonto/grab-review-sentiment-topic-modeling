# Analisis Sentimen dan Pemodelan Topik Ulasan Aplikasi Grab

Project Akhir mata kuliah Text Mining dan Natural Language Processing.
Program Studi Teknik Informatika, Fakultas Teknik, Universitas Negeri Manado (UNIMA), Semester Ganjil 2026/2027.

Project ini mengklasifikasikan sentimen 1.000 ulasan aplikasi Grab di Google Play Store (positif, negatif, netral) dengan TF-IDF, Multinomial Naive Bayes, dan Linear SVM. Topik keluhan dicari dengan LDA, lalu dihubungkan dengan komposisi sentimen tiap topik.

## Dataset

- File: `ulasan_com_grabtaxi_passenger.csv`, 100.000 ulasan aplikasi Grab untuk penumpang (`com.grabtaxi.passenger`) sampai 31 Desember 2025.
- Kolom: Nama User, Ulasan, Rating, Tanggal, Likes, Versi App.
- Sumber: https://www.kaggle.com/datasets/pandaa12/grab-app-reviews-indonesia-google-play-store.
- Setelah 45.018 ulasan duplikat dihapus, tersisa 54.982 ulasan unik. Notebook mengambil 1.000 ulasan dari data unik itu secara acak terstratifikasi berdasarkan rating (`random_state=42`).
- Label sentimen diturunkan dari rating: bintang 1 dan 2 negatif, bintang 3 netral, bintang 4 dan 5 positif. Tidak ada anotasi manual.

## Isi repository

```
.
├── Project_Akhir_TextMining_NLP_Grab_1000_Ulasan.ipynb   # notebook utama
├── ulasan_com_grabtaxi_passenger.csv                      # dataset (atau tautan di atas)
├── requirements.txt                                       # daftar library
├── README.md
└── hasil_project/                                         # keluaran notebook
    ├── 01_distribusi_sentimen.png ... 09_sentimen_per_topik.png
    ├── dataset_preprocessing_lengkap.csv
    ├── evaluasi_perbandingan_model.csv
    ├── hasil_prediksi_data_uji.csv
    ├── hasil_topic_modeling_lda.csv
    ├── kata_kunci_topik_lda.csv
    ├── ringkasan_topik_dan_insight.csv
    ├── contoh_ulasan_per_topik.csv
    ├── metadata_project.json
    └── *.joblib                                           # model dan vectorizer
```

## Cara menjalankan

### Google Colab (cara utama)

1. Buka notebook di Colab.
2. Jalankan semua sel dari atas. Saat sel pemuatan data muncul, unggah file CSV.
3. Hasil tersimpan di folder `hasil_project/` dan diunduh sebagai `hasil_project_text_mining_grab.zip` di akhir notebook.

Stemming dengan Sastrawi memakan beberapa menit pada 1.000 ulasan.

### Komputer lokal

```bash
git clone <URL-repository-ini>
cd <nama-folder-repository>
pip install -r requirements.txt
jupyter notebook
```

Notebook memakai `google.colab.files` untuk mengunggah dan mengunduh file, dan modul itu hanya ada di Colab. Untuk menjalankannya secara lokal, lakukan tiga perubahan:

1. Hapus baris `from google.colab import files` di sel konfigurasi.
2. Di sel pemuatan data, ganti pemanggilan `files.upload()` dan pencarian file dengan:
   ```python
   file_csv = "ulasan_com_grabtaxi_passenger.csv"
   df_raw = pd.read_csv(file_csv)
   ```
3. Lewati sel terakhir yang memanggil `files.download(...)`.

Stopword NLTK diunduh otomatis oleh notebook (`nltk.download("stopwords")`), jadi perlu koneksi internet pada run pertama.

## Alur pipeline

1. Pemeriksaan data, penghapusan duplikat, dan pembentukan label dari rating.
2. Pra-pemrosesan: Unicode NFKC, huruf kecil, hapus URL, mention, angka, dan tanda baca; normalisasi 24 kata tidak baku; tokenisasi; stopword NLTK bahasa Indonesia (enam kata negasi dipertahankan); stemming Sastrawi.
3. Eksplorasi data: distribusi sentimen, panjang ulasan, 20 kata tersering, word cloud.
4. Klasifikasi: TF-IDF (unigram dan bigram, 793 fitur setelah penyaringan), split 80:20 terstratifikasi, Multinomial Naive Bayes dan Linear SVM (`class_weight="balanced"`).
5. Evaluasi: accuracy, precision, recall, F1 macro, F1 weighted, confusion matrix, dan analisis kesalahan.
6. Topic modeling: Bag of Words (235 fitur), LDA dengan 8 topik, perplexity, kata kunci, contoh ulasan, dan komposisi sentimen per topik.
7. Penyimpanan model, vectorizer, metrik, dan metadata.

## Hasil ringkas

Data uji berjumlah 197 ulasan (61 negatif, 9 netral, 127 positif).

| Model | Accuracy | Macro F1 | F1 weighted |
| --- | --- | --- | --- |
| Linear SVM | 0,7716 | 0,5131 | 0,7672 |
| Multinomial Naive Bayes | 0,7817 | 0,5006 | 0,7532 |

- Linear SVM dipilih sebagai model terbaik berdasarkan macro F1, tetapi selisihnya dengan Naive Bayes kecil dan setara dua ulasan pada accuracy.
- Tebakan "semua positif" sudah mencapai accuracy 64,5%, jadi kedua model hanya sekitar 13 poin persentase di atasnya.
- Kelas netral tidak terdeteksi oleh kedua model (F1 0,00).
- LDA menghasilkan 8 topik dengan perplexity 191,84. Topik 1, 4, 5, dan 8 memuat 226 dari 303 ulasan negatif (74,6%): pencarian pengemudi GrabFood, pembatalan pesanan dan lama menunggu, login dan pembayaran, serta pembaruan dan sistem pembatalan.

## Keterbatasan

- Sampel hanya 1.000 ulasan, dan data uji hanya 197 dengan 9 ulasan netral.
- Label berasal dari rating, sehingga sebagian ulasan berbintang tinggi yang berisi keluhan salah label.
- Daftar stopword menghapus kata bernuansa sentimen seperti "baik" dan "biasa"; 17 ulasan menjadi kosong setelah pembersihan.
- Kamus normalisasi baru berisi 24 kata, dan stemming Sastrawi kadang keliru (misalnya "pesen" menjadi "sen").
- LDA masih dipengaruhi kata umum (grab, tidak, nya, aplikasi) dan baru dievaluasi dengan perplexity.

## Pengembangan berikutnya

Memakai seluruh 54.982 ulasan unik, memperbaiki daftar stopword, memperluas kamus normalisasi, menambah data netral dan memeriksa labelnya secara manual, menghitung coherence LDA untuk beberapa jumlah topik, dan membandingkan dengan IndoBERT.

## Tim
| Fio Reifan Nur Altaf Mokoginta | 24210064 |
| Saputra Adhitia Mamonto| 24210084 |
| Nafisa Febrianti Alim | 23210012 |
| Hariyanto S | 23210152 |
| Kezya Tjanahu | 23210026 |

Dosen pengampu: Dr. Irene R. H. T. Tangkawarow, ST, MISD

## Laporan

Laporan teknis (PDF): [isi tautan atau nama file di repository].
