"""Recreate the labelled CIC IoT-DIAD 2024 flows of 02_diad2024.ipynb (cells 39-49),
this time keeping the capture file and identity columns, for the capture-aware split.

Output: data/diad2024_berfile.csv  (same rows and row order as data/diad2024_bersih.csv,
plus columns file, Src IP, Dst IP, Timestamp).
Run from the project root: .venv/Scripts/python.exe artikel/_build/label_diad_berfile.py
"""
import glob
import os

import numpy as np
import pandas as pd

LOKAL = '192.168.137.'


def label_flood(pola_file):
    kumpul = []
    for f in sorted(glob.glob(pola_file)):
        d = pd.read_csv(f)
        s = d[(d['Protocol'] == 0) &
              (d['Total Fwd Packet'] >= 1000) &
              (d['Dst IP'].str.startswith(LOKAL))].copy()
        s['file'] = os.path.basename(f)
        kumpul.append(s)
    return pd.concat(kumpul, ignore_index=True)


def label_web(d, penyerang):
    return d[(d['Src IP'] == penyerang) &
             (d['Protocol'] == 6) &
             (d['Dst Port'] == 80) &
             (d['Dst IP'].str.startswith(LOKAL))]


def dengan_file(d, path):
    d = d.copy()
    d['file'] = os.path.basename(path)
    return d


serangan_mirai = label_flood('data/diad2024/Mirai/Mirai-greeth_flood/*.csv')
serangan_ddos = label_flood('data/diad2024/DDoS/DDoS ICMP Flood/*.csv')

P_XSS = 'data/diad2024/Web-Based/XSS/XSS.pcap_Flow.csv'
P_UPL = 'data/diad2024/Web-Based/Uploading_Attack/Uploading_Attack.pcap_Flow.csv'
P_SQL = 'data/diad2024/Web-Based/SqlInjection/SqlInjection.pcap_Flow.csv'
P_BF = 'data/diad2024/BruteForce/DictionaryBruteForce/DictionaryBruteForce.pcap_Flow.csv'
P_RECON = 'data/diad2024/Recon/VulnerabilityScan/VulnerabilityScan.pcap_Flow.csv'
P_BEN = 'data/diad2024/Benign/BenignTraffic.pcap_Flow.csv'
P_DOS = 'data/diad2024/DoS/DoS-SYN_Flood/DoS-SYN_Flood.pcap_Flow.csv'

serangan_xss = dengan_file(label_web(pd.read_csv(P_XSS), '192.168.137.147'), P_XSS)
serangan_upl = dengan_file(label_web(pd.read_csv(P_UPL), '192.168.137.147'), P_UPL)

bf = pd.read_csv(P_BF)
serangan_bf = dengan_file(bf[(bf['Src IP'] == '192.168.137.65') &
                             (bf['Protocol'] == 6) &
                             (bf['Dst Port'].isin([22, 554]))], P_BF)

serangan_sql = dengan_file(label_web(pd.read_csv(P_SQL), '192.168.137.178'), P_SQL)
serangan_web = pd.concat([serangan_sql, serangan_xss, serangan_upl])

recon = pd.read_csv(P_RECON)
serangan_recon = dengan_file(recon[(recon['Src IP'] == '192.168.137.178') &
                                   (recon['Dst IP'].str.startswith(LOKAL))], P_RECON)

benign = dengan_file(pd.read_csv(P_BEN), P_BEN)

korban_dos = ['192.168.137.187', '192.168.137.63', '192.168.137.77']
kumpul = []
for potong in pd.read_csv(P_DOS, chunksize=500_000):
    s = potong[(potong['Src IP'] == '192.168.137.182') &
               (potong['Protocol'] == 6) &
               (potong['Dst IP'].isin(korban_dos))]
    kumpul.append(s.sample(frac=0.02, random_state=42))
serangan_dos = dengan_file(pd.concat(kumpul).sample(n=20_000, random_state=42), P_DOS)

bagian = {'Benign': benign.sample(n=20_000, random_state=42),
          'BruteForce': serangan_bf,
          'DDoS': serangan_ddos,
          'DoS': serangan_dos,
          'Mirai': serangan_mirai,
          'Recon': serangan_recon.sample(n=20_000, random_state=42),
          'Web': serangan_web}

potongan = []
for kelas, d in bagian.items():
    d = d.copy()
    d['kelas'] = kelas
    potongan.append(d)
data24 = pd.concat(potongan, ignore_index=True)
print('before cleaning:', data24.shape)

identitas = ['Flow ID', 'Src IP', 'Src Port', 'Dst IP', 'Dst Port',
             'Protocol', 'Timestamp', 'Label']
fitur24 = [c for c in data24.columns if c not in identitas + ['kelas', 'file']]
konstan = [c for c in fitur24 if data24[c].nunique() <= 1]
fitur24 = [c for c in fitur24 if c not in konstan]
print('constant columns:', konstan)

sebelum = len(data24)
data24 = data24.replace([np.inf, -np.inf], np.nan)
data24 = data24.dropna(subset=fitur24)
data24 = data24.drop_duplicates(subset=fitur24 + ['kelas'])
print('features:', len(fitur24), '| dropped:', sebelum - len(data24), '| left:', len(data24))
print(data24['kelas'].value_counts())

keluar = data24[fitur24 + ['kelas', 'file', 'Src IP', 'Dst IP', 'Timestamp']].reset_index(drop=True)

# Check against the file used in all earlier experiments: same rows, same order, same values.
lama = pd.read_csv('data/diad2024_bersih.csv')
assert list(lama.columns) == fitur24 + ['kelas'], 'feature columns differ'
assert len(lama) == len(keluar), f'row count differs: {len(lama)} vs {len(keluar)}'
assert (lama['kelas'].values == keluar['kelas'].values).all(), 'class order differs'
a = lama[fitur24].to_numpy(dtype=float)
b = keluar[fitur24].to_numpy(dtype=float)
assert np.allclose(a, b, rtol=1e-9, atol=0, equal_nan=True), 'feature values differ'
print('OK: identical to data/diad2024_bersih.csv (rows, order, values)')
print(keluar.groupby('kelas')['file'].nunique())

keluar.to_csv('data/diad2024_berfile.csv', index=False)
print('saved data/diad2024_berfile.csv', keluar.shape)
