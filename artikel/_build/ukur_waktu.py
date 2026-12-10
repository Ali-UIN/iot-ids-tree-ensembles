"""Controlled timing benchmark for the article (Table 5 time column and soft-voting cost).

Why: the original per-fold times were recorded in different sessions while the laptop was
also doing other work, so they are not comparable (e.g. baseline XGBoost on CICIoT2023 ranged
from 36.7 s to 153.1 s across folds). This script re-runs the baseline models and the
soft-voting ensemble with the exact settings and folds of notebooks 03 and 04, interleaving
the four configurations inside each fold so that background load affects them equally.
It also re-checks that the macro-F1 per fold matches the stored results.

Run from the project root with the project venv:
    .venv/Scripts/python.exe artikel/_build/ukur_waktu.py
Output: artikel/_build/waktu_terkontrol.csv
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

KELUAR = Path("artikel/_build/waktu_terkontrol.csv")


def load(path, drop):
    d = pd.read_csv(path)
    y = LabelEncoder().fit_transform(d["kelas"])
    return d.drop(columns=drop), y


def make_model(name):
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6,
                             tree_method="hist", n_jobs=-1, random_state=42)
    return LGBMClassifier(n_estimators=300, learning_rate=0.05, reg_lambda=1.0,
                          min_child_samples=20, n_jobs=-1, random_state=42, verbose=-1)


def fit_predict(config, Xa, ya, Xu):
    if config == "Soft voting":
        rf = make_model("Random Forest").fit(Xa, ya, sample_weight=compute_sample_weight("balanced", ya))
        xgb = make_model("XGBoost").fit(Xa, ya)
        lgbm = make_model("LightGBM").fit(Xa, ya)
        proba = np.mean([m.predict_proba(Xu) for m in (rf, xgb, lgbm)], axis=0)
        return proba.argmax(axis=1)
    return make_model(config).fit(Xa, ya).predict(Xu)


def main():
    configs = ["Random Forest", "XGBoost", "LightGBM", "Soft voting"]
    datasets = [("CICIoT2023", *load("data/ciciot2023_bersih.csv", ["Label", "kelas"])),
                ("DIAD 2024", *load("data/diad2024_bersih.csv", ["kelas"]))]
    rows = []
    for name, X, y in datasets:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for fold, (ia, iu) in enumerate(skf.split(X, y), start=1):
            for config in configs:
                t0 = time.perf_counter()
                pred = fit_predict(config, X.iloc[ia], y[ia], X.iloc[iu])
                sec = time.perf_counter() - t0
                rows.append({"dataset": name, "lipatan": fold, "model": config, "detik": round(sec, 1),
                             "f1_macro": f1_score(y[iu], pred, average="macro")})
                print(f"{name:10s} fold {fold} {config:13s} {sec:6.1f} s  F1 {rows[-1]['f1_macro']:.4f}", flush=True)
                pd.DataFrame(rows).to_csv(KELUAR, index=False)
    print("done")


if __name__ == "__main__":
    main()
