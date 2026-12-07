# `detection/workstream/reports/aci_iot_2023/` — ACI-IoT-2023 Benchmark Artifacts

## Purpose
Stores the canonical empirical outputs from running the detection pipeline on the real-world **ACI IoT Network Traffic Dataset 2023** (`1,231,411` raw records across 12 classes; `88,784` sampled flows; `71,027` train / `17,757` held-out test flows).

## Key Files & Subfolders
| Path | Description |
| :--- | :--- |
| `audit_summary.md`, `data_audit.json`, `data_audit.csv`, `label_counts.csv` | Raw dataset audit statistics (1,231,411 rows, 85 columns, 12 classes, missing/infinite counts). |
| `modeling_sample.csv`, `split_manifest.json` | Sampled 88,784-row dataset and stratified 80/20 split manifest with zero-leakage verification. |
| `traditional_metrics.{json,csv}`, `traditional_classification_report.csv`, `traditional_confusion_matrix.csv`, `traditional_probabilities.npz`, `traditional_test_predictions.csv` | Traditional ML ensemble outputs and continuous class probabilities. |
| `results/run_manifest.json`, `results/{hard,soft}/` | Comparative Hard vs. Soft Voting metrics, McNemar ($\chi^2 = 25.69, p < 0.0001$), and 1,000-resample paired bootstrap CI for Traditional ML. |
| `dl/dl_metrics.{json,csv}`, `dl/dl_probabilities.npz`, `dl/results/run_manifest.json`, `dl/results/{hard,soft}/` | Deep Learning ensemble outputs, continuous probabilities, and Hard vs. Soft Voting statistical comparison. |
| `pilot_traditional_alerts.json`, `pilot_dl_alerts.json` | Baseline Hard Voting 20-alert exports (byte-identical to `snapshots/baseline_hard_voting/`). |
| `pilot_{traditional,dl}_alerts_{hard,soft}.json`, `pilot_{traditional,dl}_alerts_20.json` | Dual-strategy Schema v1.1 pilot alert exports across identical `flow_id`s. |
| `pilot_manifest.{json,csv}`, `pilot_20_alerts.csv`, `alert_validation_report.json` | Stratified 20-flow pilot metadata and Draft 2020-12 validation report (0 errors). |

## Relationships
* Consumed by `eval/build_results.py`, `tests/test_hard_voting_regression.py`, and `generation/run_pilot.py`.
