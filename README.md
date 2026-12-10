# Random Forest, XGBoost and LightGBM for IoT attack classification on CICIoT2023 and CIC IoT-DIAD 2024

Code and results for the article *Comparison of LightGBM, XGBoost, and Random Forest for IoT network attack
classification on the CICIoT2023 and CIC IoT-DIAD 2024 datasets* (M. I. Ali, K. Raharjo, M. N. Hilman,
M. R. Kamal; Universitas Islam Negeri K.H. Abdurrahman Wahid Pekalongan), submitted to JUTI: Jurnal Ilmiah
Teknologi Informasi.

The study compares the three tree ensembles on a common seven-class label space (Benign, BruteForce, DDoS, DoS,
Mirai, Recon, Web) under one protocol: stratified five-fold cross-validation, macro-F1 with its spread across
folds, a shortcut-feature ablation, four improvement stages (class weights, SMOTE, Optuna tuning, soft voting),
and sensitivity analyses of the CIC IoT-DIAD 2024 labels and folds.

## Contents

| Path | What it does |
|---|---|
| `01_kenalan_data.ipynb` | CICIoT2023: maps the 34 labels to 7 classes, caps each class at 2,000 records per file (Merged01 to Merged10), removes NaN/inf and duplicates. Output `data/ciciot2023_bersih.csv` (104,364 records, 39 features). |
| `02_diad2024.ipynb` | CIC IoT-DIAD 2024 (flow-based): rule-based labelling that keeps attacker-initiated flows only (the label column of the CSV files is a placeholder). Cells from "Revisi: label DDoS dan Mirai dari semua potongan" onward produce the final `data/diad2024_bersih.csv` (62,723 flows, 69 features). |
| `03_baseline.ipynb` | Baseline comparison, per-class F1, confusion matrices, feature importance, shortcut-feature ablation. |
| `04_improve.ipynb` | Improvement stages: class weights, SMOTE, nested Optuna tuning (15 trials, 15,000-record subsample), soft voting. |
| `05_tabel_gambar.ipynb` | Tables and figures from the stored results. |
| `artikel/_build/label_diad_berfile.py` | Re-creates the CIC IoT-DIAD 2024 labels with the capture file and source address kept, and asserts that the rows are identical to `diad2024_bersih.csv`. |
| `artikel/_build/revisi_mayor.py` | Neutral soft voting (both datasets), packet-count ablation and capture-aware split on CIC IoT-DIAD 2024. |
| `artikel/_build/revisi_host.py` | Attacker-held-out split: DDoS and Mirai flows grouped by attacking host (StratifiedGroupKFold). |
| `artikel/_build/analisis.py` | Paired and corrected resampled t-tests (Nadeau and Bengio) and error analysis from `hasil/`. |
| `artikel/_build/ukur_waktu.py` | Controlled timing run (all configurations interleaved within each fold). |
| `artikel/_build/gambar.py` | Figures of the article. |
| `hasil/` | Per-fold results (`*_per_lipatan.csv`), out-of-fold predictions (`*.npz`), summaries and logs. |

Variable names and notebook comments are in Indonesian (for example `lipatan` = fold, `kelas` = class,
`hasil` = results, `bersih` = cleaned).

## Labelling rules for CIC IoT-DIAD 2024 (flow-based)

| Class | Capture | Rule |
|---|---|---|
| Benign | BenignTraffic | all flows (20,000 sampled) |
| BruteForce | DictionaryBruteForce | source 192.168.137.65, TCP, destination port 22 or 554 |
| DDoS | DDoS-ICMP_Flood (27 files) | protocol 0, at least 1,000 forward packets, destination in 192.168.137.0/24 |
| DoS | DoS-SYN_Flood | source 192.168.137.182, TCP, destination one of three victim hosts (20,000 sampled) |
| Mirai | Mirai-greeth_flood (29 files) | same rule as DDoS |
| Recon | VulnerabilityScan | source 192.168.137.178, destination in 192.168.137.0/24 (20,000 sampled) |
| Web | SqlInjection, XSS, Uploading_Attack | attacking host, TCP, destination port 80, destination in 192.168.137.0/24 |

Spoofing is excluded from both datasets. Identity columns (flow ID, addresses, ports, protocol, timestamp, label)
and seven constant columns are dropped before training.

## Data

The datasets are not redistributed here. Download them from the Canadian Institute for Cybersecurity:

- CICIoT2023: <https://www.unb.ca/cic/datasets/iotdataset-2023.html> (CSV files `Merged01.csv` to `Merged10.csv`)
- CIC IoT-DIAD 2024: <https://www.unb.ca/cic/datasets/iot-diad-2024.html> (Anomaly Detection, flow-based features)

Expected layout:

```
data/
  ciciot2023/Merged01.csv ... Merged10.csv
  diad2024/Benign/BenignTraffic.pcap_Flow.csv
  diad2024/BruteForce/DictionaryBruteForce/DictionaryBruteForce.pcap_Flow.csv
  diad2024/DDoS/DDoS ICMP Flood/DDoS-ICMP_Flood*.pcap_Flow.csv      (27 files)
  diad2024/DoS/DoS-SYN_Flood/DoS-SYN_Flood.pcap_Flow.csv
  diad2024/Mirai/Mirai-greeth_flood/Mirai-greeth_flood*.pcap_Flow.csv (29 files)
  diad2024/Recon/VulnerabilityScan/VulnerabilityScan.pcap_Flow.csv
  diad2024/Web-Based/{SqlInjection,XSS,Uploading_Attack}/*.pcap_Flow.csv
```

## How to reproduce

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Run everything from the repository root, in this order:

1. Notebooks `01` to `05` (all random seeds are fixed at 42).
2. `python artikel/_build/label_diad_berfile.py`
3. `python artikel/_build/revisi_mayor.py` (about 25 minutes on a 6-core laptop)
4. `python artikel/_build/revisi_host.py`
5. Optional: `analisis.py`, `ukur_waktu.py`, `gambar.py`

The scripts re-check the stored baseline: every per-fold macro-F1 must match `hasil/baseline_per_lipatan.csv`.

## Main results (macro-F1, mean ± SD over five folds)

| Dataset | Random Forest | XGBoost | LightGBM | Soft voting (selected / neutral) |
|---|---|---|---|---|
| CICIoT2023 | 0.7066 ± 0.0040 | 0.7263 ± 0.0052 | 0.7285 ± 0.0037 | 0.7322 ± 0.0021 / 0.7269 ± 0.0026 |
| CIC IoT-DIAD 2024 | 0.9658 ± 0.0059 | 0.9857 ± 0.0041 | 0.9856 ± 0.0036 | 0.9860 ± 0.0034 / 0.9860 ± 0.0038 |

The CIC IoT-DIAD 2024 scores are within-capture results with rule-based labels and should not be compared
directly with studies that use folder-derived labels or capture-level splits; see the article for the
sensitivity analyses.

## Licence

Code: MIT (see `LICENSE`). The datasets remain under the terms of the Canadian Institute for Cybersecurity.
