"""
Ames Housing — Web Prediksi Harga Rumah (Streamlit)
Kelompok 3 · Universitas Pamulang

Implementasi web dari notebook `Ames_Housing_ML_(Mechine_Learning).ipynb`.
Pola UI mengikuti app referensi telco-churn-web: satu halaman dengan tabs,
sidebar pemilih model, prediksi tunggal & massal (CSV), benchmark notebook.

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

# ---------------------------------------------------------------- design tokens
# Palet tervalidasi (dataviz): biru #257de0 (seri), merah #dc3c3d (status
# anomali), hijau #0aac23 (status terbaik); diverging biru↔abu↔merah.
INK, INK2 = "#191919", "#666666"
GRID, BASE, SURF = "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, BLUE_DEEP = "#257de0", "#1757ac"
RED, GREEN = "#dc3c3d", "#0aac23"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIV = [[0.0, BLUE], [0.5, "#efefef"], [1.0, "#ec4647"]]
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

st.markdown(
    """<style>
    :root {
      --brand:#257de0; --brand-deep:#1757ac; --ink:#191919; --ink2:#666666;
      --surface:#ffffff; --plane:#f9f9f9; --line:#e7e7e7;
      --ring:rgba(11,11,11,.10); --good:#0aac23; --critical:#dc3c3d;
    }
    .block-container {padding-top:1.6rem; max-width:1330px;}
    [data-testid="stAppViewContainer"] {background:var(--plane);}
    [data-testid="stHeader"] {background:transparent;}
    [data-testid="stSidebar"] {background:var(--surface); border-right:1px solid var(--line);}
    [data-testid="stSidebar"] .block-container {padding-top:1.4rem;}

    /* hero */
    .hero {background:linear-gradient(135deg,#1757ac 0%,#257de0 60%,#338ced 100%);
           border-radius:16px; padding:26px 30px; color:#fff; margin-bottom:1.1rem;
           box-shadow:0 6px 24px rgba(23,87,172,.18);}
    .hero-eyebrow {font-size:.72rem; letter-spacing:.14em; font-weight:700;
                   opacity:.85; text-transform:uppercase; margin-bottom:6px;}
    .hero h1 {margin:0 0 6px; font-size:1.9rem; font-weight:800; color:#fff;}
    .hero p {margin:0 0 14px; opacity:.92; font-size:.95rem;}
    .hero-chips {display:flex; flex-wrap:wrap; gap:8px;}
    .hero-chips span {background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.28);
                      border-radius:999px; padding:4px 12px; font-size:.78rem; font-weight:600;}

    /* metric cards */
    div[data-testid="stMetric"] {background:var(--surface); border:1px solid var(--ring);
        border-radius:12px; padding:14px 16px; box-shadow:0 1px 3px rgba(11,11,11,.05);
        transition:border-color .15s, box-shadow .15s;}
    div[data-testid="stMetric"]:hover {border-color:rgba(37,125,224,.45);
        box-shadow:0 3px 10px rgba(11,11,11,.08);}
    div[data-testid="stMetricLabel"] {font-size:.78rem; color:var(--ink2);
        text-transform:uppercase; letter-spacing:.05em; font-weight:600;}
    div[data-testid="stMetricValue"] {color:var(--ink); font-weight:700;}

    /* tabs pills (Streamlit >=1.6x: React Aria, role=tab) */
    [data-testid="stTabs"] [role="tablist"] {gap:6px; border-bottom:none;
        background:var(--surface); border:1px solid var(--ring); border-radius:999px;
        padding:5px; width:fit-content; max-width:100%; overflow-x:auto;}
    [data-testid="stTabs"] [role="tab"] {border-radius:999px; padding:6px 14px;
        font-size:.85rem; font-weight:600; color:var(--ink2); background:transparent;}
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        background:var(--brand); color:#fff;}
    [data-testid="stTabs"] .react-aria-SelectionIndicator {display:none;}

    /* headings, cards, widgets */
    [data-testid="stSubheader"] {border-left:3px solid var(--brand); padding-left:10px;
        font-weight:700; color:var(--ink);}
    [data-testid="stForm"] {background:var(--surface); border:1px solid var(--ring);
        border-radius:14px; padding:20px;}
    [data-testid="stExpander"] {border:1px solid var(--ring); border-radius:12px;
        background:var(--surface);}
    [data-testid="stDataFrame"] {border:1px solid var(--ring); border-radius:12px;}
    [data-testid="stAlert"] {border-radius:12px;}
    .stButton > button, [data-testid="stBaseButton-primary"] {border-radius:9px; font-weight:600;}
    [data-testid="stCaptionContainer"] {color:var(--ink2);}
    hr {border-color:var(--line);}

    /* team card (sidebar & footer) */
    .team-card {background:var(--plane); border:1px solid var(--ring); border-radius:12px;
        padding:14px;}
    .team-title {font-weight:700; font-size:.85rem; color:var(--ink); margin-bottom:2px;}
    .team-sub {font-size:.75rem; color:var(--ink2); margin-bottom:10px;}
    .member {display:flex; align-items:center; gap:10px; padding:6px 0;}
    .avatar {width:34px; height:34px; border-radius:50%; background:var(--brand);
        color:#fff; display:flex; align-items:center; justify-content:center;
        font-weight:700; font-size:.78rem; flex-shrink:0;}
    .member-name {font-size:.83rem; font-weight:600; color:var(--ink); line-height:1.2;}
    .member-nim {font-size:.72rem; color:var(--ink2); font-variant-numeric:tabular-nums;}
    </style>""",
    unsafe_allow_html=True,
)


def chrome(fig: go.Figure, height: int = 380, title: str | None = None,
           legend: bool = False, kind: str = "cartesian",
           **layout_kwargs) -> go.Figure:
    """Tema chart seragam: ink, grid hairline, hover, font sistem."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=SURF,
        font=dict(family=FONT, color=INK, size=13),
        title=dict(text=title, font=dict(size=15, color=INK), x=0, xanchor="left")
        if title else None,
        margin=dict(l=10, r=14, t=52 if title else 26, b=10),
        hoverlabel=dict(bgcolor=SURF, bordercolor=GRID,
                        font=dict(color=INK, size=12, family=FONT)),
        hovermode="closest",
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                    font=dict(color=INK2)),
        coloraxis_colorbar=dict(thickness=12, outlinewidth=0,
                                tickfont=dict(color=INK2)),
        bargap=0.35,
        **layout_kwargs,
    )
    if kind == "heat":
        fig.update_xaxes(showgrid=False, zeroline=False, showline=False,
                         ticks="", tickfont=dict(color=INK2))
        fig.update_yaxes(showgrid=False, zeroline=False, showline=False,
                         ticks="", tickfont=dict(color=INK2), autorange="reversed")
        return fig
    value_on_x = kind == "barh"
    fig.update_xaxes(
        showgrid=value_on_x, gridcolor=GRID, gridwidth=1, zeroline=False,
        showline=not value_on_x, linecolor=BASE, linewidth=1,
        ticks="outside", tickcolor=BASE, tickfont=dict(color=INK2),
        title_font=dict(color=INK2),
    )
    fig.update_yaxes(
        showgrid=not value_on_x, gridcolor=GRID, gridwidth=1, zeroline=False,
        showline=value_on_x, linecolor=BASE, linewidth=1,
        ticks="outside", tickcolor=BASE, tickfont=dict(color=INK2),
        title_font=dict(color=INK2),
    )
    return fig


TEAM_HTML = """
<div class="team-card">
  <div class="team-title">👥 Kelompok 3</div>
  <div class="team-sub">Universitas Pamulang</div>
  <div class="member"><div class="avatar">AU</div>
    <div><div class="member-name">Ali Usman</div>
    <div class="member-nim">241011400899</div></div></div>
  <div class="member"><div class="avatar">PD</div>
    <div><div class="member-name">Puspa Indah Maya Dewi</div>
    <div class="member-nim">241011400837</div></div></div>
</div>
"""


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
MODEL_FEATURES = list(INFO["medians"].keys())
TOP_FEATS = [f for f in INFO["feature_importances"]["gb"]
             if f not in ("Id", "TotalSF")][:12]
ADV_FEATS = [f for f in MODEL_FEATURES
             if f not in TOP_FEATS + ["Id", "TotalSF"]]


def make_row(inputs: dict) -> pd.DataFrame:
    """Satu baris prediksi: median data latih + isian pengguna + TotalSF."""
    row = {**INFO["medians"], **inputs}
    row["Id"] = 99999
    row["TotalSF"] = row["TotalBsmtSF"] + row["GrLivArea"]
    return pd.DataFrame([row])[MODEL_FEATURES]


# ---------------------------------------------------------------- hero & sidebar
best = min(INFO["models"], key=lambda m: m["MAE"])
st.markdown(
    f"""
<div class="hero">
  <div class="hero-eyebrow">ML Capstone · Universitas Pamulang</div>
  <h1>🏠 Ames Housing — Prediksi Harga Rumah</h1>
  <p>Analisis &amp; prediksi harga jual rumah di Ames, Iowa · dikembangkan dari
     notebook <i>Ames_Housing_ML</i> menjadi aplikasi web interaktif.</p>
  <div class="hero-chips">
    <span>👥 Kelompok 3</span>
    <span>📊 {INFO['n_rows']:,} transaksi</span>
    <span>🧮 {df_full.shape[1] - 1} fitur</span>
    <span>🏆 {best['name']} · MAE {fmt_usd(best['MAE'])} · R² {best['R2']:.3f}</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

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
    st.markdown(TEAM_HTML, unsafe_allow_html=True)

model = store["models"][model_name]
tuned = next(m for m in INFO["models"]
             if m["name"] == f"{model_name} (tuned)")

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
                           color_discrete_sequence=[BLUE])
        fig.add_vline(x=df_full[TARGET].mean(), line_dash="dash",
                      line_color=INK2, annotation_text="rata-rata",
                      annotation_font_color=INK2)
        chrome(fig, 360, yaxis_title="Jumlah rumah", xaxis_title="Harga jual ($)")
        st.plotly_chart(fig, width="stretch")
        st.caption("Distribusi menceng kanan → ditangani RobustScaler "
                   "di dalam pipeline (bukan log-transform target).")
    with right:
        st.markdown("**10 fitur paling berkorelasi dengan harga (Spearman)**")
        tc = pd.Series(INFO["top_corr"]).head(10).sort_values()
        fig = px.bar(pd.DataFrame({"Fitur": tc.index, "ρ": tc.values}),
                     x="ρ", y="Fitur", orientation="h",
                     color_discrete_sequence=[BLUE])
        chrome(fig, 360, kind="barh")
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Kualitas keseluruhan vs harga** — fitur paling berpengaruh")
    fig = px.scatter(df_num, x="OverallQual", y=TARGET, opacity=0.55,
                     trendline="lowess", trendline_color_override=INK2,
                     color_discrete_sequence=[BLUE], render_mode="svg")
    fig.update_traces(marker=dict(size=7, line=dict(width=0)))
    chrome(fig, 400, xaxis_title="OverallQual (1–10)", yaxis_title="SalePrice ($)")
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
                         color_discrete_sequence=[RED],
                         labels={"value": "% kosong", "index": "Fitur"})
            chrome(fig, max(300, 22 * len(miss)), kind="barh")
            st.plotly_chart(fig, width="stretch")
            st.caption("Kolom numerik diimputasi median **di dalam pipeline**, "
                       "hanya belajar dari data latih.")

    with e2:
        cols = list(INFO["top_corr"].keys())
        cm = df_num[cols + [TARGET]].corr(method="spearman")
        fig = px.imshow(cm, aspect="auto", color_continuous_scale=DIV,
                        zmin=-1, zmax=1)
        chrome(fig, 620, "Heatmap Korelasi Spearman — Top 15 Fitur vs SalePrice",
               kind="heat")
        st.plotly_chart(fig, width="stretch")
        st.caption("Biru = korelasi negatif, merah = positif · arahkan kursor "
                   "untuk nilai ρ. Spearman (non-parametrik) menangkap hubungan "
                   "non-linear-monotonik, tidak bias linieritas seperti Pearson.")

    with e3:
        mi = pd.Series(INFO["mi_scores"], name="MI").sort_values()
        fig = px.bar(pd.DataFrame({"Fitur": mi.index, "MI": mi.values}),
                     x="MI", y="Fitur", orientation="h", color="MI",
                     color_continuous_scale=SEQ)
        chrome(fig, 540, "Top 15 Fitur — Skor Mutual Information (non-linear)",
               kind="barh")
        st.plotly_chart(fig, width="stretch")
        with st.expander("📋 Lihat tabel skor MI"):
            st.dataframe(mi.sort_values(ascending=False).rename("Skor MI")
                         .to_frame(), width="stretch")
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
        .highlight_min("MAE", color="#d9f2dd")
        .highlight_max("R2", color="#d9f2dd"),
        width="stretch", hide_index=True,
    )
    labels = [n + (" 🏆" if n == best["name"] else "") for n in tbl["name"]]
    colors = [GREEN if n == best["name"] else BLUE for n in tbl["name"]]
    fig = go.Figure(go.Bar(
        x=labels, y=tbl["MAE"], marker_color=colors, marker_line_width=0,
        text=[fmt_usd(v) for v in tbl["MAE"]], textposition="outside",
        textfont=dict(color=INK), width=0.55,
        hovertemplate="%{x}<br>MAE $%{y:,.0f}<extra></extra>",
    ))
    chrome(fig, 380, "MAE tiap model (makin rendah makin baik) · 🏆 = terbaik")
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Prediksi vs harga aktual (test set)**")
        sc = INFO["scatter"]
        key = "y_pred" if model_name == "Gradient Boosting" else "y_pred_rf"
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sc["y_true"], y=sc[key], mode="markers", name=model_name,
            marker=dict(color=BLUE, opacity=0.6, size=7, line=dict(width=0)),
            hovertemplate="Aktual $%{x:,.0f}<br>Prediksi $%{y:,.0f}<extra></extra>",
        ))
        lo, hi = min(sc["y_true"]), max(sc["y_true"])
        fig.add_trace(go.Scatter(
            x=[lo, hi], y=[lo, hi], mode="lines", name="Prediksi sempurna",
            line=dict(color=INK2, dash="dash", width=2),
            hoverinfo="skip",
        ))
        chrome(fig, 420, legend=True,
               xaxis_title="Harga aktual ($)", yaxis_title="Harga prediksi ($)")
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown(f"**Feature importance — {model_name}**")
        key = "gb" if model_name == "Gradient Boosting" else "rf"
        imp = pd.Series(INFO["feature_importances"][key]).head(15).sort_values()
        fig = px.bar(pd.DataFrame({"Fitur": imp.index, "Importance": imp.values}),
                     x="Importance", y="Fitur", orientation="h",
                     color="Importance", color_continuous_scale=SEQ)
        chrome(fig, 420, kind="barh")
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
                lambda v: "background-color:#fde3e3" if v > 10 else None,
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
                         color_discrete_map={"Normal": BLUE, "Anomali": RED},
                         opacity=0.6, render_mode="svg",
                         symbol="Status",
                         symbol_map={"Normal": "circle", "Anomali": "x"})
        fig.update_traces(marker=dict(size=8, line=dict(width=0)))
        fig.update_traces(selector=dict(name="Anomali"),
                          marker=dict(size=9, line=dict(width=2)))
        chrome(fig, 460, "Deteksi Anomali Data Latih — TotalSF vs SalePrice",
               legend=True)
        st.plotly_chart(fig, width="stretch")
        st.caption("Anomali dideteksi untuk analisis; data latih tetap dipakai "
                   "utuh karena RF & GB robust terhadap pencilan.")

    with a3:
        cum = INFO["pca"]["cumulative_variance"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(range(1, len(cum) + 1)), y=cum,
                                 mode="lines+markers",
                                 name="Kumulatif varians",
                                 line=dict(color=BLUE, width=2),
                                 marker=dict(size=8, color=BLUE,
                                             line=dict(width=0)),
                                 hovertemplate="%{x} PC → %{y:.1%}<extra></extra>"))
        fig.add_hline(y=0.9, line_dash="dot", line_color=RED, line_width=2,
                      annotation_text="90%", annotation_font_color=RED)
        fig.add_vline(x=INFO["pca"]["n_components_90pct"], line_dash="dot",
                      line_color=GREEN, line_width=2,
                      annotation_text=f"{INFO['pca']['n_components_90pct']} PC",
                      annotation_font_color=GREEN)
        chrome(fig, 440,
               f"PCA — {INFO['pca']['n_components_90pct']} komponen utama "
               f"mempertahankan 90% varians (dari {len(cum)} fitur)",
               xaxis_title="Jumlah komponen utama",
               yaxis_title="Varians terjelaskan (kumulatif)")
        st.plotly_chart(fig, width="stretch")

st.divider()
st.markdown(f'<div style="max-width:480px">{TEAM_HTML}</div>',
            unsafe_allow_html=True)
st.caption("Sumber data: OpenML house_prices (Ames, Iowa — De Cock, 2011) · "
           "Ilustrasi akademik, bukan penilaian properti resmi.")
