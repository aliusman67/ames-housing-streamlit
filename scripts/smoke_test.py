"""Uji cepat artefak + alur prediksi app (tanpa menjalankan server Streamlit)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
info = json.loads((ROOT / "model" / "model_info.json").read_text())
gb = joblib.load(ROOT / "model" / "gb_best.joblib")
rf = joblib.load(ROOT / "model" / "rf_best.joblib")

feats = list(info["medians"].keys())
row = {**info["medians"]}
row["Id"] = 99999
row["TotalSF"] = row["TotalBsmtSF"] + row["GrLivArea"]
X = pd.DataFrame([row])[feats]

for name, pipe in [("GB", gb), ("RF", rf)]:
    p = float(pipe.predict(X)[0])
    assert 30_000 < p < 600_000, f"{name}: prediksi tidak wajar: {p}"
    print(f"{name} prediksi rumah 'median': ${p:,.0f}  OK")

# batch: 5 rumah contoh
num = pd.read_csv(ROOT / "data" / "ames_numeric.csv")
sample = num.drop(columns=["SalePrice", "Id"]).head(5).copy()
sample["TotalSF"] = sample["TotalBsmtSF"] + sample["GrLivArea"]
sample["Id"] = 99999
preds = gb.predict(sample[feats])
assert len(preds) == 5 and np.all(preds > 0)
print("Batch 5 rumah:", ", ".join(f"${p:,.0f}" for p in preds), " OK")

# metrik masuk akal
best = min(info["models"], key=lambda m: m["MAE"])
assert best["R2"] > 0.8, best
print(f"Model terbaik: {best['name']}  MAE ${best['MAE']:,.0f}  R2 {best['R2']:.4f}")
print("SMOKE_TEST_OK")
