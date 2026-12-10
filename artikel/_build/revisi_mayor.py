"""Experiments for the three MAJOR reviewer comments.

[8]  capture-aware split on CIC IoT-DIAD 2024 (DDoS and Mirai capture files kept whole per fold)
[5]  label circularity: DIAD without packet-count features
[10] neutral soft voting: mean probability of the three plain baseline models (no class weights)

Settings are those of 03_baseline.ipynb. Run from the project root:
  .venv/Scripts/python.exe artikel/_build/revisi_mayor.py
Needs data/diad2024_berfile.csv from label_diad_berfile.py.
"""
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

MODEL = ['Random Forest', 'XGBoost', 'LightGBM']
ID24 = ['kelas', 'file', 'Src IP', 'Dst IP', 'Timestamp']

# Features that count packets directly (the DDoS/Mirai rule uses Total Fwd Packet >= 1000).
PAKET_LANGSUNG = ['Total Fwd Packet', 'Total Bwd packets', 'Subflow Fwd Packets',
                  'Subflow Bwd Packets', 'Fwd Act Data Pkts']
# Plus features computed from a packet count: packet rates and per-flow totals summed over packets.
PAKET_TURUNAN = ['Flow Packets/s', 'Fwd Packets/s', 'Bwd Packets/s',
                 'Total Length of Fwd Packet', 'Total Length of Bwd Packet',
                 'Subflow Fwd Bytes', 'Subflow Bwd Bytes',
                 'Fwd Header Length', 'Bwd Header Length']
SC24 = ['FWD Init Win Bytes', 'Bwd Init Win Bytes', 'Fwd Seg Size Min']


def buat_model(nama):
    if nama == 'Random Forest':
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    if nama == 'XGBoost':
        return XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6,
                             tree_method='hist', n_jobs=-1, random_state=42)
    if nama == 'LightGBM':
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, reg_lambda=1.0,
                              min_child_samples=20, n_jobs=-1, random_state=42, verbose=-1)


def metrik(y, pred):
    return {'accuracy': accuracy_score(y, pred),
            'precision': precision_score(y, pred, average='macro', zero_division=0),
            'recall': recall_score(y, pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y, pred, average='macro')}


def jalankan(X, y, lipatan, dataset, skema, voting=False):
    """Train the three plain baseline models on every fold; optionally average their probabilities."""
    hasil = []
    nama_oof = MODEL + (['Soft voting (neutral)'] if voting else [])
    oof = {n: np.zeros(len(y), dtype=int) for n in nama_oof}
    for k, (i_latih, i_uji) in enumerate(lipatan, start=1):
        proba = []
        for nama in MODEL:
            t0 = time.time()
            m = buat_model(nama).fit(X.iloc[i_latih], y[i_latih])
            p = m.predict_proba(X.iloc[i_uji])
            pred = m.predict(X.iloc[i_uji])
            detik = round(time.time() - t0, 1)
            proba.append(p)
            oof[nama][i_uji] = pred
            hasil.append({'dataset': dataset, 'skema': skema, 'model': nama, 'lipatan': k,
                          **metrik(y[i_uji], pred), 'detik': detik})
            print(f'{dataset} | {skema} | {nama:14s} fold {k}: F1 = {hasil[-1]["f1_macro"]:.4f} ({detik}s)', flush=True)
        if voting:
            pred = np.mean(proba, axis=0).argmax(axis=1)
            oof['Soft voting (neutral)'][i_uji] = pred
            hasil.append({'dataset': dataset, 'skema': skema, 'model': 'Soft voting (neutral)',
                          'lipatan': k, **metrik(y[i_uji], pred), 'detik': np.nan})
            print(f'{dataset} | {skema} | neutral voting fold {k}: F1 = {hasil[-1]["f1_macro"]:.4f}', flush=True)
    return pd.DataFrame(hasil), oof


def uji(a, b):
    """Paired t-test and corrected resampled t-test (Nadeau & Bengio), as in analisis.py."""
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    k = len(d)
    p = stats.ttest_rel(a, b).pvalue
    tc = d.mean() / np.sqrt(d.var(ddof=1) * (1 / k + 1 / (k - 1)))
    pc = 2 * stats.t.sf(abs(tc), k - 1)
    return {'selisih': round(d.mean(), 4), 'menang': f'{int((d > 0).sum())}/{k}',
            'p_berpasangan': round(p, 4), 'p_terkoreksi': round(pc, 4)}


# ---------------------------------------------------------------- data
d23 = pd.read_csv('data/ciciot2023_bersih.csv')
X23 = d23.drop(columns=['Label', 'kelas'])
le23 = LabelEncoder()
y23 = le23.fit_transform(d23['kelas'])

d24 = pd.read_csv('data/diad2024_berfile.csv')
X24 = d24.drop(columns=ID24)
le24 = LabelEncoder()
y24 = le24.fit_transform(d24['kelas'])
KELAS = list(le24.classes_)
assert X24.shape == (62723, 69)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
lip23 = list(skf.split(X23, y23))
lip24 = list(skf.split(X24, y24))

# ---------------------------------------------------------------- [8] capture-aware folds
# Other classes keep their record-level fold; the DDoS and Mirai capture files are
# distributed over the five folds with GroupKFold, so no file is split across folds.
fold_id = np.zeros(len(y24), dtype=int)
for k, (_, i_uji) in enumerate(lip24):
    fold_id[i_uji] = k
for kelas in ['DDoS', 'Mirai']:
    idx = np.where(d24['kelas'].values == kelas)[0]
    for k, (_, j) in enumerate(GroupKFold(n_splits=5).split(idx, groups=d24['file'].values[idx])):
        fold_id[idx[j]] = k
lip24_cap = [(np.where(fold_id != k)[0], np.where(fold_id == k)[0]) for k in range(5)]
cek = pd.crosstab(fold_id, d24['kelas'])
print(cek)
for kelas in ['DDoS', 'Mirai']:
    m = d24['kelas'] == kelas
    assert (d24[m].groupby('file').apply(lambda g: fold_id[g.index].min() == fold_id[g.index].max())).all()
    print(kelas, 'files per fold:', pd.Series(fold_id[m]).groupby(d24.loc[m, 'file'].values).first().value_counts().sort_index().tolist())

semua, oofs = [], {}

# [10] neutral voting on both datasets, record-level folds (also re-checks the baseline)
for X, y, lip, ds in [(X24, y24, lip24, 'DIAD 2024'), (X23, y23, lip23, 'CICIoT2023')]:
    h, o = jalankan(X, y, lip, ds, 'record-level, all features', voting=True)
    semua.append(h)
    oofs[(ds, 'record-level, all features')] = o

# [5] without packet-count features, record-level folds
X_p1 = X24.drop(columns=PAKET_LANGSUNG)
X_p2 = X24.drop(columns=PAKET_LANGSUNG + PAKET_TURUNAN)
for X, skema in [(X_p1, f'record-level, without direct packet counts ({X_p1.shape[1]})'),
                 (X_p2, f'record-level, without packet counts and count-derived ({X_p2.shape[1]})')]:
    h, o = jalankan(X, y24, lip24, 'DIAD 2024', skema)
    semua.append(h)
    oofs[('DIAD 2024', skema)] = o

# [8] capture-aware folds, all features and without direct packet counts
for X, skema in [(X24, 'capture-aware, all features'),
                 (X_p1, f'capture-aware, without direct packet counts ({X_p1.shape[1]})')]:
    h, o = jalankan(X, y24, lip24_cap, 'DIAD 2024', skema)
    semua.append(h)
    oofs[('DIAD 2024', skema)] = o

hasil = pd.concat(semua, ignore_index=True)
hasil.to_csv('hasil/revisi_mayor_per_lipatan.csv', index=False)
np.savez('hasil/revisi_mayor_oof.npz',
         **{f'{d}|{s}|{m}': v for (d, s), o in oofs.items() for m, v in o.items()},
         fold_capture=fold_id)

# ---------------------------------------------------------------- summaries
print('\n===== macro-F1 mean +- sd')
ring = hasil.groupby(['dataset', 'skema', 'model'], sort=False)[['accuracy', 'f1_macro']].agg(['mean', 'std']).round(4)
print(ring.to_string())
ring.to_csv('hasil/revisi_mayor_ringkas.csv')

# reproduce check against the stored baseline
base = pd.read_csv('hasil/baseline_per_lipatan.csv')
for ds in ['CICIoT2023', 'DIAD 2024']:
    for m in MODEL:
        a = hasil[(hasil.dataset == ds) & (hasil.skema == 'record-level, all features') & (hasil.model == m)].f1_macro.values
        b = base[(base.dataset == ds) & (base.model == m)].sort_values('lipatan').f1_macro.values
        print(f'reproduce {ds} {m}: max |diff| = {np.abs(a - b).max():.6f}')

print('\n===== [10] neutral voting vs best single model and vs selected ensemble')
vote = pd.read_csv('hasil/improve_voting_per_lipatan.csv')
uji_rows = []
for ds, terbaik in [('CICIoT2023', 'LightGBM'), ('DIAD 2024', 'XGBoost')]:
    netral = hasil[(hasil.dataset == ds) & (hasil.model == 'Soft voting (neutral)')].sort_values('lipatan').f1_macro.values
    b = base[(base.dataset == ds) & (base.model == terbaik)].sort_values('lipatan').f1_macro.values
    v = vote[vote.dataset == ds].sort_values('lipatan').f1_macro.values
    uji_rows.append({'dataset': ds, 'perbandingan': f'neutral voting vs {terbaik} baseline', **uji(netral, b)})
    uji_rows.append({'dataset': ds, 'perbandingan': 'selected voting vs neutral voting', **uji(v, netral)})
for ds, X_, skema in [('DIAD 2024', None, s) for s in hasil.skema.unique() if s != 'record-level, all features' and s.startswith('record')]:
    for m in MODEL:
        a = hasil[(hasil.skema == skema) & (hasil.model == m)].sort_values('lipatan').f1_macro.values
        b = base[(base.dataset == ds) & (base.model == m)].sort_values('lipatan').f1_macro.values
        uji_rows.append({'dataset': ds, 'perbandingan': f'{skema} vs all features, {m}', **uji(a, b)})
uji_df = pd.DataFrame(uji_rows)
print(uji_df.to_string())
uji_df.to_csv('hasil/revisi_mayor_uji.csv', index=False)

print('\n===== per-class F1 (out-of-fold), DIAD 2024')
per_kelas = []
for (ds, skema), o in oofs.items():
    y = y24 if ds == 'DIAD 2024' else y23
    kel = KELAS if ds == 'DIAD 2024' else list(le23.classes_)
    for m, pred in o.items():
        f = f1_score(y, pred, average=None)
        cm = confusion_matrix(y, pred)
        row = {'dataset': ds, 'skema': skema, 'model': m, **dict(zip(kel, np.round(f, 4)))}
        if ds == 'DIAD 2024':
            iD, iM = KELAS.index('DDoS'), KELAS.index('Mirai')
            row['DDoS->Mirai'] = int(cm[iD, iM])
            row['Mirai->DDoS'] = int(cm[iM, iD])
            row['DDoS/Mirai->other'] = int(cm[[iD, iM]].sum() - cm[iD, iD] - cm[iM, iM] - cm[iD, iM] - cm[iM, iD])
            row['other->DDoS/Mirai'] = int(cm[:, [iD, iM]].sum() - cm[iD, iD] - cm[iM, iM] - cm[iD, iM] - cm[iM, iD])
        per_kelas.append(row)
per_kelas = pd.DataFrame(per_kelas)
pd.set_option('display.width', 250)
print(per_kelas.to_string())
per_kelas.to_csv('hasil/revisi_mayor_per_kelas.csv', index=False)

# [12] top features of LightGBM (gain) on Set C, all data
m = buat_model('LightGBM').set_params(importance_type='gain').fit(X24.drop(columns=SC24), y24)
s = pd.Series(m.feature_importances_, index=X24.drop(columns=SC24).columns)
print('\n===== LightGBM gain, Set C (66 features)')
print((s / s.sum()).sort_values(ascending=False).head(8).round(4).to_string())
