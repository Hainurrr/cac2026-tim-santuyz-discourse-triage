# Pemetaan Diskursus dan Triase Peringatan Dini Komentar YouTube (SDG 16)

Repositori pengumpulan lomba **CAC 2026** dengan tema **SDG 16 (Peace, Justice, and Strong Institutions)**. Proyek ini membangun sistem klasifikasi 4 kelas untuk memetakan kualitas diskursus publik dan memprioritaskan antrean triase komentar agitatif serta indikasi keraguan hoaks dengan pendekatan **Human-in-the-Loop** (bukan *auto-takedown*).

## Identitas Tim

- **Kompetisi:** CAC 2026 (Tema SDG 16)
- **Nama Tim:** TIM SANTUYZ
- **Anggota:**
  - Hainur Fadillah (Ketua) - NIM: `102022430032`
  - Daven Bagus Putra Santoso - NIM: `102022400019`
  - Muhammad Haqi Aqilla - NIM: `102022400092`

## Sumber Dataset dan Metodologi

- **Dataset Sekunder:** `data/wapres_31402_gibran.csv` (31.402 komentar YouTube dari 1.845 video dan 7 kata kunci pencarian) bersumber dari Instagram [@analisis.sentiment](https://www.instagram.com/p/Df6tWOxkeW0/).
- **Kontrak 4 Label:**
  - `0` - **Opini_Umum**: doa, dukungan, atau reaksi singkat.
  - `1` - **Substantif**: pembahasan hukum, konstitusi, DPR/MPR/MK, prosedur, atau kebijakan.
  - `2` - **Skeptis**: kewaspadaan terhadap hoaks, clickbait, editan/AI, atau ajakan cek fakta.
  - `3` - **Agitatif**: seruan konfrontatif/provokasi, ALL-CAPS berlebihan, atau ujaran kasar/merendahkan.
- **Pelabelan dan Validasi:** Kurasi mempertahankan seluruh 31.402 baris (`labelable` flag). Sebanyak 1.200 sampel unik dilabeli menggunakan pendekatan *rule-assisted labeling* berbasis rubrik 4 kelas (`seed = 31402`). Evaluasi model menggunakan **5-Fold StratifiedGroupKFold berbasis `video_id`** (0 kebocoran video antar-fold, rasio ~80:20 per fold), metrik utama **Macro F1-Score**, serta `class_weight` dan tuning threshold probabilitas kelas `Agitatif`.

## Ringkasan Evaluasi Model (5-Fold StratifiedGroupKFold OOF)

| Model | Macro F1 | Weighted F1 | Agitatif Recall | Agitatif F1 | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hybrid LightGBM + Threshold (`t3 = 0.25`)** | **0.9005** | **0.9010** | **86.90%** | **0.8505** | **90.08%** |
| Hybrid LightGBM (argmax default) | 0.8996 | 0.8998 | 84.52% | 0.8452 | 90.00% |
| Fine-tuned IndoBERT (`indobert-base-p1`) | 0.7705 | 0.7773 | 52.78% | 0.5770 | 78.17% |
| Baseline TF-IDF + Linear SVM | 0.7222 | 0.7270 | 48.81% | 0.5467 | 73.17% |
| Baseline TF-IDF + Logistic Regression | 0.7165 | 0.7208 | 51.59% | 0.5394 | 72.25% |

Model terpilih adalah **Hybrid TF-IDF + 26 Fitur Metadata/Domain (LightGBM)** dengan threshold probabilitas `Agitatif` (`t3 = 0.25`). Model ini mengungguli baseline TF-IDF maupun IndoBERT *uncased* karena mempertahankan sinyal ekspresif (rasio ALL-CAPS, spasi kapital, tanda baca, panjang teks `log1p`) sekaligus indikator frasa domain, serta cepat dijalankan untuk inferensi 31.402 komentar.

## Struktur Repositori

```text
.
├── Master_Notebook.ipynb          # Notebook utama terpadu (Audit, EDA 4-Panel, Evaluasi, Dinamika 31.402, Demo, SDG 16)
├── README.md                      # Dokumentasi proyek dan identitas tim
├── requirements.txt               # Dependensi Python
├── .gitignore                     # Daftar file/folder yang diabaikan Git
├── notebooks/
│   └── 02_modeling_anggota2.ipynb # Arsip lengkap kode training dan tuning 4 model
├── data/
│   ├── wapres_31402_gibran.csv    # Dataset mentah (31.402 baris)
│   ├── data_master_31402.csv      # Dataset master hasil kurasi (31.402 baris + flag labelable & fase)
│   └── labeled_final_1200.csv     # 1.200 sampel unik berlabel 4 kelas
├── src/
│   ├── __init__.py
│   ├── preprocessing.py           # Normalisasi Unicode NFKC, pembersihan klasik, ekspresif, dan BERT
│   ├── features.py                # Ekstraksi 26 fitur metadata & indikator domain anti-leakage
│   ├── inference.py               # Loader artefak model dan helper threshold Agitatif
│   └── test_features.py           # Unit test preprocessing, fitur, dan anti-leakage
├── trained_model/
│   ├── best_model.joblib          # Bobot pipeline Hybrid LightGBM terlatih
│   ├── best_model_meta.json       # Metadata model, daftar fitur, dan threshold t3
│   └── predict.py                 # Wrapper siap pakai untuk predict_comment(text)
└── outputs/
    ├── predictions_31402.csv      # Hasil prediksi 4 kelas + probabilitas pada 31.402 komentar
    ├── model_comparison.csv       # Tabel perbandingan metrik 5-fold OOF
    ├── error_analysis_samples.csv # Sampel OOF salah prediksi untuk audit kualitas
    └── best_model_evaluation.png  # Grafik perbandingan skor F1 dan Confusion Matrix
```

## Cara Menjalankan

1. **Instal dependensi:**

```bash
pip install -r requirements.txt
```

2. **Jalankan demo inferensi dari terminal:**

```bash
python trained_model/predict.py
```

Atau panggil langsung di Python:

```python
from trained_model.predict import predict_comment

hasil = predict_comment("Prabowo harus bertanggung jawab... Dia harus di turunkan dari presiden")
print(hasil)
```

3. **Buka notebook utama:**

```bash
jupyter notebook Master_Notebook.ipynb
```

4. **Jalankan unit test (opsional):**

```bash
python src/test_features.py
```
