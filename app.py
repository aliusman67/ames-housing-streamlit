"""
Ames Housing — Web Prediksi Harga Rumah (Streamlit)

Implementasi web dari notebook `Ames_Housing_ML_(Mechine_Learning).ipynb`.
Pola UI mengikuti app referensi telco-churn-web: satu halaman dengan tabs
(Total Overview / Prediksi 1 sampel / Prediksi CSV / Benchmark), sidebar
untuk memilih model, dan model dimuat sekali via st.cache_resource.

Jalankan lokal:  streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
TARGET = "SalePrice"

st.set_page_config(
    page_title="Ames Housing | Prediksi Harga Rumah",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """<style>
    .block-container {padding-top: 2.0rem; max-width: 1330px;}
    div[data-testid="stMetric"] {padding: 12px 16px; border: 1px solid #e5eaf0;
                                 border-radius: 12px;}
    div[data-testid="stMetricLabel"] {font-size: 0.85rem;}
    </style>""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- loaders
@st.cache_data(show_spinner="Memuat dataset Ames Housing...")
def get_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    full = pd.read_csv(DATA_DIR / "ames_full.csv")
    num = pd.read_csv(DATA_DIR / "ames_numeric.csv")
    return full, num


@st.cache_resource(show_spinner="Memuat pipeline model terlatih...")
def get_store() -> dict:
    info = json.loads((MODEL_DIR / "model_info.json").read_text())
    return {
        "info": info,
        "models": {
            "Gradient Boosting": joblib.load(MODEL_DIR / "gb_best.joblib"),
            "Random Forest": joblib.load(MODEL_DIR / "rf_best.joblib"),
        },
    }


def fmt_usd(v: float) -> str:
    return f"${v:,.0f}"


try:
    df_full, df_num = get_dataset()
    store = get_store()
except Exception as exc:
    st.error("Artefak data/model tidak ditemukan. Jalankan dulu "
             "`python scripts/train_model.py` untuk membuatnya.")
    st.exception(exc)
    st.stop()

INFO = store["info"]
MODEL_FEATURES = list(INFO["medians"].keys())          # semua fitur model
TOP_FEATS = [f for f in INFO["feature_importances"]["gb"]
             if f not in ("Id", "TotalSF")][:12]        # form utama
ADV_FEATS = [f for f in MODEL_FEATURES
             if f not in TOP_FEATS + ["Id", "TotalSF"]] # form lanjutan


def make_row(inputs: dict) -> pd.DataFrame:
    """Satu baris prediksi: median data latih + isian pengguna + TotalSF."""
    row = {**INFO["medians"], **inputs}
    row["Id"] = 99999
    row["TotalSF"] = row["TotalBsmtSF"] + row["GrLivArea"]
    return pd.DataFrame([row])[MODEL_FEATURES]


# ---------------------------------------------------------------- header & sidebar
st.title("🏠 Ames Housing — Prediksi Harga Rumah")
st.caption("ML Capstone · Analisis & prediksi harga jual rumah di Ames, Iowa · "
           "Kelompok 3 — Universitas Pamulang")

with st.sidebar:
    st.header("⚙️ Konfigurasi")
    model_name = st.radio(
        "Model prediksi",
        ["Gradient Boosting", "Random Forest"],
        help="Keduanya hasil GridSearchCV (3-fold, neg-MAE) dari notebook. "
             "Gradient Boosting terpilih sebagai model terbaik.",
    )
    st.divider()
    st.markdown("**Sumber data:** OpenML `house_prices` — "
                f"{INFO['n_rows']:,} transaksi, {df_full.shape[1] - 1} fitur")
    st.caption(
        "Model dilatih offline (scripts/train_model.py) lalu disimpan sebagai "
        ".joblib — GridSearchCV butuh beberapa menit, tidak dijalankan ulang "
        "di web. Aplikasi ilustrasi akademik, bukan penilaian properti resmi."
    )
    st.link_button("📚 Dataset di OpenML",
                   "https://www.openml.org/d/42165", width="stretch")
    st.divider()
    st.markdown("**👥 Kelompok 3 — Universitas Pamulang**")
    st.markdown(
        "- Ali Usman (241011400899)\n"
        "- Puspa Indah Maya Dewi (241011400837)"
    )

model = store["models"][model_name]
tuned = next(m for m in INFO["models"]
             if m["name"] == f"{model_name} (tuned)")
best = min(INFO["models"], key=lambda m: m["MAE"])

tab_overview, tab_eda, tab_single, tab_batch, tab_bench, tab_adv = st.tabs([
    "📈 Overview",
    "🔍 Eksplorasi Data",
    "💰 Prediksi 1 Rumah",
    "📁 Prediksi dari CSV",
    "🧪 Benchmark Model",
    "🔬 Analisis Lanjutan",
])

# ================================================================ OVERVIEW
with tab_overview:
    st.subheader(f"Evaluasi pada test set independen 20% — {model_name}")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("MAE", fmt_usd(tuned["MAE"]), "rata-rata selisih prediksi",
              delta_color="off")
    k2.metric("R² Score", f"{tuned['R2']:.4f}")
    k3.metric("Jumlah Rumah", f"{INFO['n_rows']:,}")
    k4.metric("Harga Median", fmt_usd(df_num[TARGET].median()))
    st.caption(f"Parameter terbaik ({model_name}): "
               f"`{json.dumps(tuned.get('params', {}), ensure_ascii=False)}`")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Distribusi harga jual**")
        fig = px.histogram(df_full, x=TARGET, nbins=40,
                           color_discrete_sequence=["#2563eb"])
        fig.add_vline(x=df_full[TARGET].mean(), line_dash="dash",
                      annotation_text="rata-rata")
        fig.update_layout(height=360, yaxis_title="Jumlah rumah",
                          xaxis_title="Harga jual ($)")
        st.plotly_chart(fig, width="stretch")
        st.caption("Distribusi menceng kanan → ditangani RobustScaler "
                   "di dalam pipeline (bukan log-transform target).")
    with right:
        st.markdown("**10 fitur paling berkorelasi dengan harga (Spearman)**")
        tc = pd.Series(INFO["top_corr"]).head(10).sort_values()
        fig = px.bar(pd.DataFrame({"Fitur": tc.index, "ρ": tc.values}),
                     x="ρ", y="Fitur", orientation="h", color="ρ",
                     color_continuous_scale="RdBu_r")
        fig.update_layout(height=360, coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Kualitas keseluruhan vs harga** — fitur paling berpengaruh")
    fig = px.scatter(df_num, x="OverallQual", y=TARGET, opacity=0.5,
                     trendline="lowess", trendline_color_override="red",
                     color_discrete_sequence=["#2563eb"])
    fig.update_layout(height=400, xaxis_title="OverallQual (1–10)",
                      yaxis_title="SalePrice ($)")
    st.plotly_chart(fig, width="stretch")

# ================================================================ EDA
with tab_eda:
    st.subheader("Eksplorasi Data (EDA)")
    e1, e2, e3 = st.tabs(["Data & Missing Values", "Korelasi", "Mutual Information"])

    with e1:
        st.dataframe(df_full.head(200), width="stretch")
        st.caption(f"200 baris pertama dari {len(df_full):,} baris · "
                   f"{df_full.shape[1]} kolom")
        miss = df_full.isna().mean().sort_values(ascending=False)
        miss = miss[miss > 0].head(20) * 100
        if miss.empty:
            st.success("Tidak ada missing values.")
        else:
            fig = px.bar(miss, orientation="h",
                         color_discrete_sequence=["#dc2626"],
                         labels={"value": "% kosong", "index": "Fitur"})
            fig.update_layout(height=max(300, 22 * len(miss)))
            st.plotly_chart(fig, width="stretch")
            st.caption("Kolom numerik diimputasi median **di dalam pipeline**, "
                       "hanya belajar dari data latih.")

    with e2:
        cols = list(INFO["top_corr"].keys())
        cm = df_num[cols + [TARGET]].corr(method="spearman")
        fig = px.imshow(cm, text_auto=".2f", aspect="auto",
                        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title="Heatmap Korelasi Spearman — Top 15 Fitur vs SalePrice")
        fig.update_layout(height=640)
        st.plotly_chart(fig, width="stretch")
        st.caption("Spearman (non-parametrik) dipilih agar hubungan "
                   "non-linear-monotonik terdeteksi, tidak bias linieritas "
                   "seperti Pearson.")

    with e3:
        mi = pd.Series(INFO["mi_scores"], name="MI").sort_values()
        fig = px.bar(pd.DataFrame({"Fitur": mi.index, "MI": mi.values}),
                     x="MI", y="Fitur", orientation="h", color="MI",
                     color_continuous_scale="Teal",
                     title="Top 15 Fitur — Skor Mutual Information (non-linear)")
        fig.update_layout(height=560, coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
        st.caption("Mutual Information menangkap ketergantungan apa pun "
                   "(termasuk non-linear) antara fitur dan harga — "
                   "pelengkap korelasi Spearman.")

# ================================================================ SINGLE
with tab_single:
    st.subheader("Masukkan informasi rumah untuk diprediksi")
    st.caption(
        "12 fitur utama ditampilkan di bawah; fitur lain bisa dibuka pada "
        "expander. Kolom yang tidak diubah memakai **median data latih** "
        "(strategi imputasi model). `TotalSF` dihitung otomatis dari "
        "TotalBsmtSF + GrLivArea."
    )
    inputs: dict = {}
    with st.form("house_prediction"):
        grid = st.columns(3)
        for i, feat in enumerate(TOP_FEATS):
            med = INFO["medians"][feat]
            rng = INFO["ranges"][feat]
            is_int = float(med).is_integer()
            with grid[i % 3]:
                inputs[feat] = st.number_input(
                    feat,
                    min_value=float(rng["min"]),
                    max_value=float(rng["max"]) + 1e6,
                    value=float(med),
                    step=1.0 if is_int else 0.5,
                    format="%.0f" if is_int else "%.1f",
                    help=f"Default = median data latih · rentang data "
                         f"{rng['min']:,.0f}–{rng['max']:,.0f}",
                )
        with st.expander("⚙️ Fitur lanjutan (default: median data latih)"):
            grid2 = st.columns(3)
            for i, feat in enumerate(ADV_FEATS):
                med = INFO["medians"][feat]
                rng = INFO["ranges"][feat]
                is_int = float(med).is_integer()
                with grid2[i % 3]:
                    inputs[feat] = st.number_input(
                        feat,
                        min_value=float(rng["min"]),
                        max_value=float(rng["max"]) + 1e6,
                        value=float(med),
                        step=1.0 if is_int else 0.5,
                        format="%.0f" if is_int else "%.1f",
                        key=f"adv_{feat}",
                    )
        submitted = st.form_submit_button("🔮 Prediksi Harga Rumah",
                                          type="primary")

    if submitted:
        pred = float(model.predict(make_row(inputs))[0])
        a, b, c = st.columns(3)
        a.metric("Harga Prediksi", fmt_usd(pred))
        b.metric("Rentang Wajar (±1 MAE)",
                 f"{fmt_usd(pred - tuned['MAE'])} – {fmt_usd(pred + tuned['MAE'])}")
        c.metric("vs Median Ames", f"{pred / df_num[TARGET].median():.2f}×")
        lo, hi = df_num[TARGET].min(), df_num[TARGET].max()
        st.progress(float(np.clip((pred - lo) / (hi - lo), 0, 1)))
        st.caption(
            f"Posisi prediksi pada rentang harga dataset "
            f"({fmt_usd(lo)} – {fmt_usd(hi)}). Ini estimasi statistik model, "
            f"bukan penilaian (appraisal) resmi."
        )
        imp = INFO["feature_importances"]["gb"]
        drivers = sorted(TOP_FEATS, key=lambda f: -imp.get(f, 0))[:5]
        st.markdown("**Faktor penentu utama:** "
                    + ", ".join(f"`{f}` = {inputs[f]:,.0f}" for f in drivers))

# ================================================================ BATCH
with tab_batch:
    st.subheader("Prediksi massal dari file CSV")
    st.write(
        "CSV minimal memuat **OverallQual, GrLivArea, TotalBsmtSF**; kolom "
        "fitur lain yang tidak ada akan diisi median data latih. Kolom "
        "`SalePrice`/`Id` boleh ikut untuk pembanding."
    )
    sample = df_num.drop(columns=[TARGET, "Id"]).head(5).copy()
    sample["TotalSF"] = sample["TotalBsmtSF"] + sample["GrLivArea"]
    st.download_button(
        "⬇️ Unduh CSV contoh (5 rumah)",
        sample.to_csv(index=False).encode("utf-8-sig"),
        file_name="ames_housing_input_sample.csv", mime="text/csv",
    )
    upload = st.file_uploader("Pilih CSV data rumah", type="csv")
    if upload is not None:
        try:
            data = pd.read_csv(upload)
        except Exception as exc:
            st.error(f"CSV tidak terbaca: {exc}")
            st.stop()
        required = ["OverallQual", "GrLivArea", "TotalBsmtSF"]
        missing = [c for c in required if c not in data.columns]
        if missing:
            st.error("Kolom wajib tidak ada: " + ", ".join(missing))
        elif data.empty:
            st.warning("CSV tidak berisi baris.")
        else:
            prepared = pd.DataFrame(index=data.index)
            n_imputed = 0
            for feat in MODEL_FEATURES:
                if feat == "Id":
                    prepared[feat] = 99999
                elif feat == "TotalSF":
                    continue
                elif feat in data.columns:
                    prepared[feat] = pd.to_numeric(data[feat], errors="coerce")
                else:
                    prepared[feat] = INFO["medians"][feat]
                    n_imputed += 1
            prepared["TotalSF"] = prepared["TotalBsmtSF"] + prepared["GrLivArea"]
            preds = model.predict(prepared[MODEL_FEATURES])
            result = data.copy()
            result["predicted_price"] = np.round(preds, 0).astype(int)
            if n_imputed:
                st.warning(f"{n_imputed} fitur tidak ada di CSV → diisi median "
                           f"data latih (prediksi kurang personal).")
            st.success(f"Berhasil memprediksi {len(result):,} rumah.")
            st.dataframe(result.head(100), width="stretch")
            st.download_button(
                "⬇️ Unduh hasil prediksi (CSV)",
                result.to_csv(index=False).encode("utf-8-sig"),
                file_name="ames_housing_predictions.csv", mime="text/csv",
                type="primary",
            )

# ================================================================ BENCHMARK
with tab_bench:
    st.subheader("Perbandingan model — hasil GridSearchCV dari notebook")
    st.caption(
        "Angka di bawah dicatat dari pelatihan offline (scripts/train_model.py, "
        "replika notebook): split 80/20 → imputasi+RobustScaler dalam pipeline → "
        "GridSearchCV 3-fold (scoring neg-MAE). Bukan hasil dijalankan ulang di web."
    )
    tbl = pd.DataFrame(INFO["models"])[["name", "MAE", "R2"]]
    st.dataframe(
        tbl.style.format({"MAE": "${:,.0f}", "R2": "{:.4f}"})
        .highlight_min("MAE", color="#86efac")
        .highlight_max("R2", color="#86efac"),
        width="stretch", hide_index=True,
    )
    fig = px.bar(tbl, x="name", y="MAE", color="name",
                 labels={"name": "Model", "MAE": "MAE ($)"},
                 title="MAE tiap model (makin rendah makin baik)")
    fig.update_layout(height=380, showlegend=False)
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Prediksi vs harga aktual (test set)**")
        sc = INFO["scatter"]
        key = "y_pred" if model_name == "Gradient Boosting" else "y_pred_rf"
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sc["y_true"], y=sc[key], mode="markers", name=model_name,
            marker=dict(color="#2563eb", opacity=0.6, size=7),
        ))
        lo, hi = min(sc["y_true"]), max(sc["y_true"])
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                                 name="Prediksi sempurna",
                                 line=dict(color="red", dash="dash")))
        fig.update_layout(height=420, xaxis_title="Harga aktual ($)",
                          yaxis_title="Harga prediksi ($)")
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown(f"**Feature importance — {model_name}**")
        key = "gb" if model_name == "Gradient Boosting" else "rf"
        imp = pd.Series(INFO["feature_importances"][key]).head(15).sort_values()
        fig = px.bar(pd.DataFrame({"Fitur": imp.index, "Importance": imp.values}),
                     x="Importance", y="Fitur", orientation="h",
                     color="Importance", color_continuous_scale="Viridis")
        fig.update_layout(height=420, coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Temuan utama dari notebook**")
    st.markdown(
        f"- Model terbaik: **{best['name']}** — MAE {fmt_usd(best['MAE'])}, "
        f"R² {best['R2']:.4f}.\n"
        "- Split dilakukan **sebelum** preprocessing; imputasi & scaling di "
        "dalam pipeline → bebas *data leakage*.\n"
        "- Fitur rekayasa `TotalSF` (TotalBsmtSF + GrLivArea) konsisten masuk "
        "daftar fitur terpenting.\n"
        "- Korelasi Spearman & Mutual Information dipakai agar hubungan "
        "non-linear tidak terlewat."
    )
    st.warning(
        "Catatan: web memuat model hasil tuning yang sudah disimpan (.joblib). "
        "Untuk mereplikasi seluruh proses GridSearchCV, jalankan "
        "`scripts/train_model.py` atau notebook asli."
    )

# ================================================================ ADVANCED
with tab_adv:
    st.subheader("Analisis lanjutan dari notebook")
    a1, a2, a3 = st.tabs(["Multikolinearitas (VIF)",
                          "Anomali (Isolation Forest)", "Reduksi Dimensi (PCA)"])

    with a1:
        vif = pd.DataFrame(
            [(k, v) for k, v in INFO["vif"].items()], columns=["Fitur", "VIF"]
        ).sort_values("VIF", ascending=False)
        st.dataframe(
            vif.style.map(
                lambda v: "background-color:#fecaca" if v > 10 else None,
                subset="VIF",
            ).format({"VIF": "{:.1f}"}),
            width="stretch", hide_index=True,
        )
        st.caption(
            "VIF > 10 (merah) = multikolinearitas. `TotalSF` tinggi karena "
            "merupakan jumlah `TotalBsmtSF` + `GrLivArea` — wajar. Model pohon "
            "(RF/GB) toleran; untuk model linear fitur ganda perlu direduksi."
        )

    with a2:
        out = INFO["outliers"]
        dfo = pd.DataFrame({
            "TotalSF": out["totalSF"],
            "SalePrice": out["saleprice"],
            "Status": np.where(out["is_anomaly"], "Anomali", "Normal"),
        })
        st.info(f"Isolation Forest (kontaminasi 5%) menandai "
                f"**{out['n_anomaly']:,} anomali** dari "
                f"{out['n_anomaly'] + out['n_clean']:,} data latih.")
        fig = px.scatter(dfo, x="TotalSF", y="SalePrice", color="Status",
                         color_discrete_map={"Normal": "#2563eb",
                                             "Anomali": "#dc2626"},
                         opacity=0.6,
                         title="Deteksi Anomali Data Latih — TotalSF vs SalePrice")
        fig.update_layout(height=460)
        st.plotly_chart(fig, width="stretch")
        st.caption("Anomali dideteksi untuk analisis; data latih tetap dipakai "
                   "utuh karena RF & GB robust terhadap pencilan.")

    with a3:
        cum = INFO["pca"]["cumulative_variance"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(range(1, len(cum) + 1)), y=cum,
                                 mode="lines+markers",
                                 name="Kumulatif varians",
                                 line=dict(color="#2563eb")))
        fig.add_hline(y=0.9, line_dash="dot", line_color="red",
                      annotation_text="90%")
        fig.add_vline(x=INFO["pca"]["n_components_90pct"], line_dash="dot",
                      line_color="green")
        fig.update_layout(
            height=440,
            title=f"PCA — {INFO['pca']['n_components_90pct']} komponen utama "
                  f"mempertahankan 90% varians (dari {len(cum)} fitur)",
            xaxis_title="Jumlah komponen utama",
            yaxis_title="Varians terjelaskan (kumulatif)",
        )
        st.plotly_chart(fig, width="stretch")

st.divider()
st.caption(
    "👥 **Kelompok 3 — Universitas Pamulang** · "
    "Ali Usman (241011400899) · Puspa Indah Maya Dewi (241011400837)"
)
st.caption("Sumber data: OpenML house_prices (Ames, Iowa — De Cock, 2011) · "
           "Ilustrasi akademik, bukan penilaian properti resmi.")
