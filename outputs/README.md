# `outputs/` — Notebooks, Evaluation Summaries & Pilot Artifacts

## Purpose
Stores experiment notebooks, compiled evaluation tables, generated pilot reports, and the preserved Kaggle export bundle.

## Contents
| Path | Description |
| :--- | :--- |
| `project-clarity.ipynb` | Kaggle GPU execution notebook running Stages 1–5 on `ACI-IoT-2023.csv` (audit, preprocessing, Traditional & DL training, Soft/Hard voting, and pilot SHAP alert export). |
| `eval_results.md` | Compiled ACI-IoT-2023 dataset sampling specification, upstream Hard vs. Soft Voting comparison table, and downstream pilot reliability table (`SYS-01`..`SYS-04`). |
| `generation_run.log` | Execution log from the Sprint 1 `generation/run_pilot.py` run (80 reports). |
| `pilot_reports/` | 160 generated pilot report artifacts (`SYS-01`..`SYS-04` × 20 alerts in `.json` and `.md` formats). |
| `clarity_real_aci_results/` | Preserved raw Kaggle export bundle (`models/` and `reports/`) from the ACI-IoT-2023 run. |

## Relationships
* `eval_results.md` is updated by `eval/build_results.py`.
* `pilot_reports/` is populated by `generation/run_pilot.py`.
