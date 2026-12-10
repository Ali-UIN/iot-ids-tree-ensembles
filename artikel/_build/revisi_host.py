"""Stricter leakage test for CIC IoT-DIAD 2024: hold out attacking hosts.

DDoS and Mirai flows are grouped by source address (the attacking host) and the groups are
spread over five folds with StratifiedGroupKFold, so no attacker contributes flows to both the
training and the test fold. The two hosts that appear in both DDoS and Mirai form one group each,
so they are held out for both classes at once. Other classes keep their record-level folds.
Run from the project root: .venv/Scripts/python.exe artikel/_build/revisi_host.py
"""
import importlib.util

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

# reuse model settings and the training loop of revisi_mayor.py without running it
src = open('artikel/_build/revisi_mayor.py', encoding='utf-8').read().split('# ---------------------------------------------------------------- data')[0]
ns = {}
exec(src, ns)
jalankan, PAKET_LANGSUNG = ns['jalankan'], ns['PAKET_LANGSUNG']

d24 = pd.read_csv('data/diad2024_berfile.csv')
X24 = d24.drop(columns=['kelas', 'file', 'Src IP', 'Dst IP', 'Timestamp'])
le = LabelEncoder()
y24 = le.fit_transform(d24['kelas'])
KELAS = list(le.classes_)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_id = np.zeros(len(y24), dtype=int)
for k, (_, i_uji) in enumerate(skf.split(X24, y24)):
    fold_id[i_uji] = k

idx = np.where(d24['kelas'].isin(['DDoS', 'Mirai']).values)[0]
sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
for k, (_, j) in enumerate(sgk.split(idx, y24[idx], groups=d24['Src IP'].values[idx])):
    fold_id[idx[j]] = k
lipatan = [(np.where(fold_id != k)[0], np.where(fold_id == k)[0]) for k in range(5)]

sub = d24.iloc[idx].assign(fold=fold_id[idx])
assert (sub.groupby('Src IP')['fold'].nunique() == 1).all(), 'a host is split across folds'
print(pd.crosstab(sub['fold'], sub['kelas']))
print('hosts per fold:', sub.groupby(['fold', 'kelas'])['Src IP'].nunique().unstack().to_string())

semua, oofs = [], {}
for X, skema in [(X24, 'attacker-held-out, all features'),
                 (X24.drop(columns=PAKET_LANGSUNG), 'attacker-held-out, without direct packet counts (64)')]:
    h, o = jalankan(X, y24, lipatan, 'DIAD 2024', skema)
    semua.append(h)
    oofs[skema] = o
hasil = pd.concat(semua, ignore_index=True)
hasil.to_csv('hasil/revisi_host_per_lipatan.csv', index=False)
np.savez('hasil/revisi_host_oof.npz', **{f'{s}|{m}': v for s, o in oofs.items() for m, v in o.items()},
         fold_host=fold_id)

print(hasil.groupby(['skema', 'model'], sort=False)[['accuracy', 'f1_macro']].agg(['mean', 'std', 'min', 'max']).round(4).to_string())
iD, iM = KELAS.index('DDoS'), KELAS.index('Mirai')
rows = []
for s, o in oofs.items():
    for m, pred in o.items():
        cm = confusion_matrix(y24, pred)
        f = f1_score(y24, pred, average=None)
        rows.append({'skema': s, 'model': m, **dict(zip(KELAS, np.round(f, 4))),
                     'DDoS->Mirai': cm[iD, iM], 'Mirai->DDoS': cm[iM, iD],
                     'DDoS/Mirai->other': cm[[iD, iM]].sum() - cm[iD, iD] - cm[iM, iM] - cm[iD, iM] - cm[iM, iD],
                     'other->DDoS/Mirai': cm[:, [iD, iM]].sum() - cm[iD, iD] - cm[iM, iM] - cm[iD, iM] - cm[iM, iD]})
pk = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(pk.to_string())
pk.to_csv('hasil/revisi_host_per_kelas.csv', index=False)
