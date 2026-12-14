"""
Melatih model Ames Housing sesuai notebook `Ames_Housing_ML_(Mechine_Learning).ipynb`
sekali saja (offline), lalu menyimpan artefak yang dipakai aplikasi Streamlit:

    data/ames_full.csv        -> dataset lengkap (semua kolom)
    data/ames_numeric.csv     -> kolom numerik saja (basis pemodelan)
    model/rf_best.joblib      -> pipeline Random Forest hasil GridSearchCV
    model/gb_best.joblib      -> pipeline Gradient Boosting hasil GridSearchCV
    model/model_info.json     -> metrik, feature importance, VIF, MI, PCA, median,
                                 prediksi vs aktual, hasil Isolation Forest

Jalankan:  python scripts/train_model.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestRegressor,
)
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

TARGET = "SalePrice"
RANDOM_STATE = 42


def log(msg: str) -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------
# 1. Ambil data (OpenML `house_prices`, sama seperti notebook) & simpan CSV
# ----------------------------------------------------------------------
log("Mem-fetching Ames Housing data dari OpenML...")
ames = fetch_openml(name="house_prices", as_frame=True, parser="pandas")
df = ames.frame.copy()
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df.to_csv(DATA_DIR / "ames_full.csv", index=False)

df_numeric = df.select_dtypes(include=[np.number]).copy()
df_numeric.to_csv(DATA_DIR / "ames_numeric.csv", index=False)
log(f"Dataset tersimpan: {df.shape[0]} baris, {df.shape[1]} kolom "
    f"({df_numeric.shape[1]} numerik)")

# ----------------------------------------------------------------------
# 2. Split di awal (cekcok leakage) + feature engineering TotalSF
# ----------------------------------------------------------------------
X = df_numeric.drop(columns=[TARGET])
y = df_numeric[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
X_train, X_test = X_train.copy(), X_test.copy()
for X_ in (X_train, X_test):
    X_["TotalSF"] = X_["TotalBsmtSF"] + X_["GrLivArea"]

numeric_features = X_train.columns.tolist()
preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", RobustScaler()),
])

# ----------------------------------------------------------------------
# 3. Baseline: Linear Regression, RF dasar, RF lebih dalam
# ----------------------------------------------------------------------
def evaluate(pipe, name):
    y_pred = pipe.predict(X_test)
    res = {
        "name": name,
        "MAE": float(mean_absolute_error(y_test, y_pred)),
        "R2": float(r2_score(y_test, y_pred)),
    }
    log(f"{name:<28s} MAE ${res['MAE']:>12,.2f}   R2 {res['R2']:.4f}")
    return res, y_pred


info_models = []

lin = Pipeline([("prep", preprocessor), ("reg", LinearRegression())]).fit(X_train, y_train)
r, _ = evaluate(lin, "Linear Regression")
info_models.append(r)

rf_base = Pipeline([
    ("prep", preprocessor),
    ("reg", RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
]).fit(X_train, y_train)
r, _ = evaluate(rf_base, "Random Forest (baseline)")
info_models.append(r)

rf_new = Pipeline([
    ("prep", preprocessor),
    ("reg", RandomForestRegressor(n_estimators=200, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1)),
]).fit(X_train, y_train)
r, y_pred_new = evaluate(rf_new, "Random Forest (TotalSF)")
info_models.append(r)

# ----------------------------------------------------------------------
# 4. GridSearchCV: Random Forest & Gradient Boosting (via pipeline)
# ----------------------------------------------------------------------
log("GridSearch Random Forest...")
grid_rf = GridSearchCV(
    Pipeline([
        ("prep", preprocessor),
        ("reg", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)),
    ]),
    {
        "reg__n_estimators": [100, 200],
        "reg__max_depth": [10, 20, None],
        "reg__min_samples_split": [2, 5],
    },
    cv=3,
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
)
grid_rf.fit(X_train, y_train)
best_rf = grid_rf.best_estimator_
r, y_pred_rf = evaluate(best_rf, "Random Forest (tuned)")
r["params"] = {k: str(v) for k, v in grid_rf.best_params_.items()}
info_models.append(r)

log("GridSearch Gradient Boosting...")
grid_gb = GridSearchCV(
    Pipeline([
        ("prep", preprocessor),
        ("reg", GradientBoostingRegressor(random_state=RANDOM_STATE)),
    ]),
    {
        "reg__n_estimators": [100, 150, 200],
        "reg__learning_rate": [0.05, 0.1],
        "reg__max_depth": [3, 4, 5],
    },
    cv=3,
    scoring="neg_mean_absolute_error",
)
grid_gb.fit(X_train, y_train)
best_gb = grid_gb.best_estimator_
r, y_pred_gb = evaluate(best_gb, "Gradient Boosting (tuned)")
r["params"] = {k: str(v) for k, v in grid_gb.best_params_.items()}
info_models.append(r)

# ----------------------------------------------------------------------
# 5. Analisis pendukung: MI, VIF, korelasi, Isolation Forest, PCA
# ----------------------------------------------------------------------
X_train_imputed = pd.DataFrame(
    SimpleImputer(strategy="median").fit_transform(X_train), columns=X_train.columns
)

mi_scores = pd.Series(
    mutual_info_regression(X_train_imputed, y_train, random_state=RANDOM_STATE),
    index=X_train.columns,
).sort_values(ascending=False)

# VIF (statsmodels di-import lokal agar app tidak perlu statsmodels)
try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    X_vif = X_train_imputed[["OverallQual", "TotalSF", "1stFlrSF", "2ndFlrSF"]]
    vif = {
        f: float(variance_inflation_factor(X_vif.values, i))
        for i, f in enumerate(X_vif.columns)
    }
except ImportError:
    # Formula ekuivalen: VIF_i = R2_i dari regresi fitur i thd sisanya
    vif = {}
    arr = X_train_imputed[["OverallQual", "TotalSF", "1stFlrSF", "2ndFlrSF"]].values
    for i in range(arr.shape[1]):
        yv = arr[:, i]
        xv = np.delete(arr, i, axis=1)
        xv = np.column_stack([np.ones(len(xv)), xv])
        beta = np.linalg.lstsq(xv, yv, rcond=None)[0]
        ss_res = float(np.sum((yv - xv @ beta) ** 2))
        ss_tot = float(np.sum((yv - yv.mean()) ** 2))
        vif[["OverallQual", "TotalSF", "1stFlrSF", "2ndFlrSF"][i]] = 1.0 / (1 - ss_res / ss_tot)

corr = df_numeric.corr(method="spearman")[TARGET].drop(TARGET)
top_corr = corr.reindex(corr.abs().sort_values(ascending=False).index)[:15]

# Isolation Forest pada data latih (kontaminasi 5%)
iso = IsolationForest(contamination=0.05, random_state=RANDOM_STATE)
anomaly_labels = iso.fit_predict(X_train_imputed)

# PCA: kumulatif varians yang dijelaskan
scaler = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
pca = PCA(random_state=RANDOM_STATE)  # PCA deterministic; arg utk kompat. tidak dipakai
X_scaled = scaler.fit_transform(X_train)
pca.fit(X_scaled)
cum_var = np.cumsum(pca.explained_variance_ratio_)
n_90 = int(np.argmax(cum_var >= 0.90) + 1)
log(f"PCA: {n_90} komponen utama utk 90% varians (dari {X_train.shape[1]} fitur)")

# ----------------------------------------------------------------------
# 6. Simpan artefak
# ----------------------------------------------------------------------
joblib.dump(best_rf, MODEL_DIR / "rf_best.joblib", compress=("zlib", 3))
joblib.dump(best_gb, MODEL_DIR / "gb_best.joblib", compress=("zlib", 3))

def importances(pipe):
    s = pd.Series(
        pipe.named_steps["reg"].feature_importances_, index=X_train.columns
    ).sort_values(ascending=False)
    return {k: float(v) for k, v in s.head(20).items()}

info = {
    "trained_at": pd.Timestamp.now().isoformat(timespec="seconds"),
    "n_rows": int(df.shape[0]),
    "n_features_numeric": int(df_numeric.shape[1] - 1),
    "n_features_model": int(X_train.shape[1]),
    "models": info_models,
    "best_model": "gb_best" if info_models[-1]["MAE"] < info_models[-2]["MAE"] else "rf_best",
    "medians": {k: float(v) for k, v in X_train.median().items()},
    "ranges": {
        c: {"min": float(X_train[c].min()), "max": float(X_train[c].max())}
        for c in X_train.columns
    },
    "mi_scores": {k: float(v) for k, v in mi_scores.head(15).items()},
    "top_corr": {k: float(v) for k, v in top_corr.items()},
    "vif": vif,
    "feature_importances": {
        "rf": importances(best_rf),
        "gb": importances(best_gb),
    },
    "scatter": {
        "y_true": [float(v) for v in y_test],
        "y_pred": [float(v) for v in y_pred_gb],
        "y_pred_rf": [float(v) for v in y_pred_rf],
    },
    "pca": {
        "cumulative_variance": [float(v) for v in cum_var],
        "n_components_90pct": n_90,
    },
    "outliers": {
        "totalSF": [float(v) for v in X_train["TotalSF"]],
        "saleprice": [float(v) for v in y_train],
        "is_anomaly": [bool(a == -1) for a in anomaly_labels],
        "n_anomaly": int(np.sum(anomaly_labels == -1)),
        "n_clean": int(np.sum(anomaly_labels == 1)),
    },
}
(MODEL_DIR / "model_info.json").write_text(json.dumps(info, indent=1))

log("Artefak tersimpan di model/ dan data/. Selesai.")
