# 🏠 Ames Housing — Web Prediksi Harga Rumah (Streamlit)

Implementasi web dari notebook **`Ames_Housing_ML_(Mechine_Learning).ipynb`**.
Pola UI mengikuti app referensi *telco-churn-web*: satu halaman dengan **tabs**,
sidebar untuk memilih model, prediksi tunggal & massal (CSV), dan tab
benchmark hasil pelatihan notebook.

Dataset: **Ames, Iowa** — 1.460 transaksi penjualan rumah, target `SalePrice`
([OpenML `house_prices`](https://www.openml.org/d/42165)).

## 👥 Kelompok 3 — Universitas Pamulang

| Nama | NIM |
|---|---|
| Ali Usman | 241011400899 |
| Puspa Indah Maya Dewi | 241011400837 |

## ✨ Struktur Aplikasi (tabs)

| Tab | Isi |
|---|---|
| 📈 Overview | KPI model (MAE, R²), distribusi harga, top korelasi Spearman, OverallQual vs harga |
| 🔍 Eksplorasi Data | data mentah, missing values, heatmap korelasi Spearman, Mutual Information |
| 💰 Prediksi 1 Rumah | form 12 fitur utama + expander fitur lanjutan → harga prediksi, rentang ±MAE, posisi vs median |
| 📁 Prediksi dari CSV | unduh CSV contoh → unggah CSV rumah → prediksi massal → unduh hasil |
| 🧪 Benchmark Model | perbandingan Linear/RF/GB hasil GridSearchCV, prediksi vs aktual, feature importance |
| 🔬 Analisis Lanjutan | VIF (multikolinearitas), Isolation Forest (anomali), PCA (reduksi dimensi) |

Sidebar: pilih **Gradient Boosting** atau **Random Forest** (keduanya hasil
tuning), informasi sumber data.

## 🧠 Metodologi (dipertahankan dari notebook)

1. **Train/test split 80/20 sebelum preprocessing** → mencegah *data leakage*.
2. **Feature engineering**: `TotalSF = TotalBsmtSF + GrLivArea`.
3. **Pipeline**: `SimpleImputer(median)` → `RobustScaler` → regressor.
4. **GridSearchCV** (3-fold, scoring neg-MAE) untuk Random Forest &
   Gradient Boosting; dibandingkan dengan Linear Regression & RF baseline.
5. Analisis pendukung: korelasi **Spearman** (non-parametrik),
   **Mutual Information**, **VIF**, **Isolation Forest**, **PCA**.

Model dilatih **sekali offline** oleh `scripts/train_model.py` lalu disimpan
sebagai `model/*.joblib` — web tinggal memuat (instan), karena GridSearchCV
butuh beberapa menit dan tidak layak dijalankan per-request.

## 🚀 Menjalankan Lokal

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# opsional — artefak data & model sudah ikut di repo:
pip install openml statsmodels
python scripts/train_model.py

streamlit run app.py
```

Akses: <http://localhost:8501>

## ☁️ Hosting

### GitHub (kode)
Repo ini di-host di GitHub.

### Streamlit Community Cloud (aplikasi live)
1. Buka <https://share.streamlit.io> → login dengan akun GitHub.
2. **Create app** → pilih repo ini, branch `main`, main file path `app.py`.
3. **Deploy** — beberapa menit kemudian aplikasi live di
   `https://<nama-app>.streamlit.app`.

> `data/*.csv` dan `model/*.joblib` di-commit agar deploy tidak perlu
> melatih ulang model atau mengakses OpenML.

## 📁 Struktur Repo

```
├── app.py                  # aplikasi Streamlit (entry point)
├── scripts/train_model.py  # replika notebook: fetch data + GridSearch + artefak
├── data/
│   ├── ames_full.csv       # dataset lengkap (81 kolom)
│   └── ames_numeric.csv    # kolom numerik (basis model)
├── model/
│   ├── rf_best.joblib      # pipeline Random Forest hasil GridSearchCV
│   ├── gb_best.joblib      # pipeline Gradient Boosting hasil GridSearchCV
│   └── model_info.json     # metrik, importance, MI, VIF, PCA, outlier, scatter
├── .streamlit/config.toml
└── requirements.txt
```

## 📊 Hasil Model

Hasil pelatihan terakhir (`model/model_info.json`, test set 20%):

| Model | MAE | R² |
|---|---|---|
| Linear Regression | $23,002 | 0.8227 |
| Random Forest (baseline) | $18,160 | 0.8849 |
| Random Forest (tuned) | $18,060 | 0.8855 |
| **Gradient Boosting (tuned)** 🏆 | **$17,582** | **0.8903** |

*Sumber data: OpenML house_prices (De Cock, 2011). Aplikasi ilustrasi akademik,
bukan penilaian (appraisal) properti resmi.*
