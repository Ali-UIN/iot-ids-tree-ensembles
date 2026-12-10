"""Angka pendukung artikel, dihitung ulang dari folder hasil/ (tidak melatih model)."""
import numpy as np, pandas as pd
from scipy import stats
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, confusion_matrix

base = pd.read_csv('hasil/baseline_per_lipatan.csv')
vote = pd.read_csv('hasil/improve_voting_per_lipatan.csv')
t12 = pd.read_csv('hasil/improve_tahap12_per_lipatan.csv')
tun = pd.read_csv('hasil/improve_tuning_per_lipatan.csv')

def uji(a, b, nama):
    d = np.asarray(a) - np.asarray(b); k = len(d)
    t, p = stats.ttest_rel(a, b)
    # corrected resampled t-test (Nadeau & Bengio 2003): var * (1/k + n_uji/n_latih), k-fold -> n_uji/n_latih = 1/(k-1)
    tc = d.mean() / np.sqrt(d.var(ddof=1) * (1 / k + 1 / (k - 1)))
    pc = 2 * stats.t.sf(abs(tc), k - 1)
    try: w = stats.wilcoxon(a, b).pvalue
    except Exception: w = float('nan')
    print(f'{nama}: selisih={d.mean():+.4f} sd={d.std(ddof=1):.4f} menang={int((d>0).sum())}/{k} | t={t:.2f} p={p:.4f} | terkoreksi t={tc:.2f} p={pc:.4f} | wilcoxon p={w:.4f}')
    print('   per lipatan:', np.round(d, 4))

for ds in ['CICIoT2023', 'DIAD 2024']:
    v = vote[vote.dataset == ds].sort_values('lipatan').f1_macro.values
    for m in ['LightGBM', 'XGBoost', 'Random Forest']:
        b = base[(base.dataset == ds) & (base.model == m)].sort_values('lipatan').f1_macro.values
        uji(v, b, f'{ds} voting vs baseline {m}')
    for tahap, df in [('bobot', t12), ('smote', t12), ('tuning', tun)]:
        for m in ['LightGBM', 'XGBoost', 'Random Forest']:
            a = df[(df.dataset == ds) & (df.tahap == tahap) & (df.model == m)].sort_values('lipatan').f1_macro.values
            b = base[(base.dataset == ds) & (base.model == m)].sort_values('lipatan').f1_macro.values
            uji(a, b, f'{ds} {tahap} vs baseline {m}')
b23 = base[base.dataset == 'CICIoT2023']
uji(b23[b23.model == 'LightGBM'].sort_values('lipatan').f1_macro.values, b23[b23.model == 'XGBoost'].sort_values('lipatan').f1_macro.values, '2023 LGBM vs XGB')
uji(b23[b23.model == 'LightGBM'].sort_values('lipatan').f1_macro.values, b23[b23.model == 'Random Forest'].sort_values('lipatan').f1_macro.values, '2023 LGBM vs RF')
b24 = base[base.dataset == 'DIAD 2024']
uji(b24[b24.model == 'XGBoost'].sort_values('lipatan').f1_macro.values, b24[b24.model == 'LightGBM'].sort_values('lipatan').f1_macro.values, '2024 XGB vs LGBM')
uji(b24[b24.model == 'XGBoost'].sort_values('lipatan').f1_macro.values, b24[b24.model == 'Random Forest'].sort_values('lipatan').f1_macro.values, '2024 XGB vs RF')
print('akurasi voting:', vote.groupby('dataset').accuracy.agg(['mean', 'std']).round(4).to_dict())
print('waktu voting:', vote.groupby('dataset').detik.mean().round(1).to_dict())

d23 = pd.read_csv('data/ciciot2023_bersih.csv')
le = LabelEncoder(); y23 = le.fit_transform(d23['kelas']); kelas = list(le.classes_)
ob = np.load('hasil/baseline_oof.npz'); ov = np.load('hasil/improve_voting_oof.npz'); o12 = np.load('hasil/improve_tahap12_oof.npz')
print('kunci tahap12:', list(o12.keys())[:6])
pv = ov['CICIoT2023_voting']
cm = confusion_matrix(y23, pv, normalize='true')
print('CM voting 2023 (baris=asli):'); print(pd.DataFrame(cm, index=kelas, columns=kelas).round(3))
pl = ob['23_LightGBM']
print('CM LGBM baseline 2023:'); print(pd.DataFrame(confusion_matrix(y23, pl, normalize='true'), index=kelas, columns=kelas).round(3))
t = pd.DataFrame(index=kelas)
for m in ['Random Forest', 'XGBoost', 'LightGBM']:
    t[m + ' base'] = f1_score(y23, ob['23_' + m], average=None)
    t[m + ' bobot'] = f1_score(y23, o12['CICIoT2023_bobot_' + m], average=None)
    t[m + ' smote'] = f1_score(y23, o12['CICIoT2023_smote_' + m], average=None)
print(t.round(4).T)
fitur = [c for c in d23.columns if c not in ('Label', 'kelas')]
kembar = d23.duplicated(subset=fitur, keep=False)
g = d23[kembar].groupby(fitur)['kelas'].transform('nunique')
konflik = pd.Series(False, index=d23.index); konflik[g.index] = g > 1
print('baris dalam kelompok konflik:', int(konflik.sum()), 'dari', len(d23), f'({konflik.mean():.2%})')
salah = pv != y23
print('salah voting:', int(salah.sum()), '| salah & konflik:', int((salah & konflik.values).sum()), f'({(salah & konflik.values).sum()/salah.sum():.2%} dari kesalahan)')
dd = np.isin(y23, [kelas.index('DDoS'), kelas.index('DoS')]) & np.isin(pv, [kelas.index('DDoS'), kelas.index('DoS')]) & salah
print('salah DDoS<->DoS:', int(dd.sum()), '| di antaranya konflik:', int((dd & konflik.values).sum()))
print('jumlah per kelas 2023:', np.bincount(y23))
d24 = pd.read_csv('data/diad2024_bersih.csv', usecols=['kelas'])
y24 = LabelEncoder().fit_transform(d24['kelas'])
print('F1 per kelas 2024 voting:', np.round(f1_score(y24, ov['DIAD 2024_voting'], average=None), 4))
print('CM XGB baseline 2024:'); print(pd.DataFrame(confusion_matrix(y24, ob['24_XGBoost'], normalize='true'), index=kelas, columns=kelas).round(3))
sc = pd.read_csv('hasil/shortcut_per_lipatan.csv')
print(sc.groupby(['dataset', 'model'])[['accuracy', 'f1_macro']].mean().round(4))
