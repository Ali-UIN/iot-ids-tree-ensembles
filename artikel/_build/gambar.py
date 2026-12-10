"""Gambar artikel versi Indonesia (id) dan Inggris (en), dibuat dari folder hasil/.

Jalankan dari folder proyek:  .venv/Scripts/python.exe artikel/_build/gambar.py
"""
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder

plt.rcParams.update({"font.family": "Arial", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

# Palet Okabe-Ito, sama dengan notebook 05
WARNA = {"Random Forest": "#0072B2", "XGBoost": "#E69F00",
         "LightGBM": "#009E73", "Soft voting": "#CC79A7"}
TANDA = {"Random Forest": "o", "XGBoost": "s", "LightGBM": "^", "Soft voting": "D"}
M3 = ["Random Forest", "XGBoost", "LightGBM"]

TEKS = {
    "id": {
        "sken": {
            "CICIoT2023": "Semua fitur (39)",
            "2023 tanpa shortcut": "Tanpa Time_To_Live (38)",
            "2023 hanya shortcut": "Hanya Time_To_Live (1)",
            "DIAD 2024": "Semua fitur (69)",
            "2024 set C": "Set C: tanpa 3 fitur TCP (66)",
            "2024 hanya shortcut": "Hanya 3 fitur TCP (3)",
        },
        "tahap": ["Baseline", "Bobot kelas", "SMOTE", "Tuning", "Soft voting"],
        "f1": "F1 macro",
        "garis": "baseline terbaik",
        "pred": "Kelas prediksi",
        "asli": "Kelas sebenarnya",
        "alur": [
            "CICIoT2023\n(label resmi, 39 fitur)",
            "CIC IoT-DIAD 2024\n(flow-based, pelabelan berbasis aturan, 69 fitur)",
            "Pra-pemrosesan\npemetaan 7 kelas, pengambilan sampel, pembersihan",
            "Stratified 5-fold cross-validation\n(lipatan yang sama untuk semua percobaan)",
            "Baseline\nRandom Forest, XGBoost,\nLightGBM",
            "Uji fitur shortcut\nsemua fitur, tanpa,\nhanya shortcut",
            "Tahap peningkatan\nbobot kelas, SMOTE,\nOptuna, soft voting",
            "Evaluasi\nakurasi, presisi, recall, F1 macro, F1 per kelas, confusion matrix",
        ],
    },
    "en": {
        "sken": {
            "CICIoT2023": "All features (39)",
            "2023 tanpa shortcut": "Without Time_To_Live (38)",
            "2023 hanya shortcut": "Time_To_Live only (1)",
            "DIAD 2024": "All features (69)",
            "2024 set C": "Set C: without 3 TCP features (66)",
            "2024 hanya shortcut": "3 TCP features only (3)",
        },
        "tahap": ["Baseline", "Class weights", "SMOTE", "Tuning", "Soft voting"],
        "f1": "Macro-F1",
        "garis": "best baseline",
        "pred": "Predicted class",
        "asli": "True class",
        "alur": [
            "CICIoT2023\n(official labels, 39 features)",
            "CIC IoT-DIAD 2024\n(flow-based, rule-based labelling, 69 features)",
            "Preprocessing\nseven-class mapping, sampling, cleaning",
            "Stratified 5-fold cross-validation\n(same folds for every experiment)",
            "Baseline\nRandom Forest, XGBoost,\nLightGBM",
            "Shortcut-feature ablation\nall features, without,\nshortcut only",
            "Improvement stages\nclass weights, SMOTE,\nOptuna, soft voting",
            "Evaluation\naccuracy, precision, recall, macro-F1, per-class F1, confusion matrix",
        ],
    },
}


def gambar_alur(L, keluar):
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def kotak(x, y, w, h, teks, isi="#F2F2F2"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=isi, ec="#333333", lw=0.9))
        ax.text(x + w / 2, y + h / 2, teks, ha="center", va="center",
                fontsize=8, linespacing=1.25)

    def panah(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#333333", lw=0.9,
                                    shrinkA=0, shrinkB=0))

    a = L["alur"]
    kotak(0.2, 8.5, 4.5, 1.2, a[0], "#FFFFFF")
    kotak(5.3, 8.5, 4.5, 1.2, a[1], "#FFFFFF")
    kotak(1.5, 6.5, 7.0, 1.1, a[2])
    kotak(1.5, 4.6, 7.0, 1.1, a[3])
    kotak(0.2, 2.2, 3.0, 1.5, a[4], "#FFFFFF")
    kotak(3.5, 2.2, 3.0, 1.5, a[5], "#FFFFFF")
    kotak(6.8, 2.2, 3.0, 1.5, a[6], "#FFFFFF")
    kotak(1.5, 0.2, 7.0, 1.1, a[7])

    panah(2.45, 8.5, 3.6, 7.6)
    panah(7.55, 8.5, 6.4, 7.6)
    panah(5.0, 6.5, 5.0, 5.7)
    for x_bawah, x_atas in [(1.7, 3.2), (5.0, 5.0), (8.3, 6.8)]:
        panah(x_atas, 4.6, x_bawah, 3.7)
        panah(x_bawah, 2.2, x_atas, 1.3)
    fig.savefig(keluar, dpi=300, bbox_inches="tight")
    plt.close(fig)


def gambar_shortcut(L, keluar):
    sc = pd.read_csv("hasil/shortcut_per_lipatan.csv")
    r = sc.groupby(["dataset", "model"])["f1_macro"].mean().unstack("model")[M3]
    grup = [("CICIoT2023", ["CICIoT2023", "2023 tanpa shortcut", "2023 hanya shortcut"]),
            ("CIC IoT-DIAD 2024", ["DIAD 2024", "2024 set C", "2024 hanya shortcut"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
    for ax, (judul, kunci) in zip(axes, grup):
        r.loc[kunci].plot.bar(ax=ax, color=[WARNA[m] for m in M3], rot=0,
                              legend=False, width=0.75)
        ax.set_xticks(range(3), [textwrap.fill(L["sken"][k], 13) for k in kunci], fontsize=8)
        ax.set_xlabel("")
        ax.set_title(judul, fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(L["f1"])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(keluar, dpi=300)
    plt.close(fig)


def gambar_improve(L, keluar):
    semua = pd.concat([
        pd.read_csv("hasil/baseline_per_lipatan.csv").assign(tahap="baseline"),
        pd.read_csv("hasil/improve_tahap12_per_lipatan.csv"),
        pd.read_csv("hasil/improve_tuning_per_lipatan.csv"),
        pd.read_csv("hasil/improve_voting_per_lipatan.csv"),
    ])
    r = semua.groupby(["dataset", "tahap", "model"])["f1_macro"].agg(["mean", "std"])
    urut = ["baseline", "bobot", "smote", "tuning", "voting"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
    for ax, ds, judul in zip(axes, ["CICIoT2023", "DIAD 2024"],
                             ["CICIoT2023", "CIC IoT-DIAD 2024"]):
        for i, m in enumerate(M3 + ["Soft voting"]):
            xs, ys, es = [], [], []
            for j, t in enumerate(urut):
                if (ds, t, m) in r.index:
                    geser = 0 if m == "Soft voting" else (i - 1) * 0.15
                    xs.append(j + geser)
                    ys.append(r.loc[(ds, t, m), "mean"])
                    es.append(r.loc[(ds, t, m), "std"])
            ax.errorbar(xs, ys, yerr=es, fmt=TANDA[m], color=WARNA[m], ms=5,
                        capsize=3, lw=1, label=m)
        terbaik = r.loc[ds].loc["baseline"]["mean"].max()
        ax.axhline(terbaik, color="#666666", ls="--", lw=0.8, label=L["garis"])
        ax.set_xticks(range(5), [textwrap.fill(t, 8) for t in L["tahap"]])
        ax.set_title(judul, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(L["f1"])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(keluar, dpi=300)
    plt.close(fig)


def gambar_cm(L, keluar):
    le = LabelEncoder()
    y = le.fit_transform(pd.read_csv("data/ciciot2023_bersih.csv", usecols=["kelas"])["kelas"])
    p = np.load("hasil/improve_voting_oof.npz")["CICIoT2023_voting"]
    fig, ax = plt.subplots(figsize=(4.6, 4.1))
    ConfusionMatrixDisplay.from_predictions(
        y, p, display_labels=le.classes_, normalize="true", values_format=".2f",
        cmap="Blues", colorbar=False, ax=ax, text_kw={"fontsize": 8})
    ax.set_xlabel(L["pred"])
    ax.set_ylabel(L["asli"])
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    fig.tight_layout()
    fig.savefig(keluar, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    for b in ("id", "en"):
        gambar_alur(TEKS[b], f"artikel/gambar/fig1_alur_{b}.png")
        gambar_shortcut(TEKS[b], f"artikel/gambar/fig2_shortcut_{b}.png")
        gambar_improve(TEKS[b], f"artikel/gambar/fig3_improve_{b}.png")
        gambar_cm(TEKS[b], f"artikel/gambar/fig4_cm_{b}.png")
    print("selesai")
