# `detection/workstream/` — Detection Workstream

## Purpose
Implements the complete, leakage-guarded intrusion detection and SHAP attribution pipeline for Project CLARITY across both Traditional ML (`RandomForest`, `XGBoost`, `MLP`) and Deep Learning (`1D-CNN`, `Bi-LSTM`, `Transformer`) ensembles.

## Directory Contents
| Path | Description |
| :--- | :--- |
| `src/` | Python pipeline modules for auditing, loading, preprocessing, training, voting, SHAP, and validation ([`src/README.md`](src/README.md)). |
| `config/` | JSON configuration profiles (`dataset_template.json`, `reference.json`) ([`config/README.md`](config/README.md)). |
| `tests/` | Pytest unit and integration suite ([`tests/README.md`](tests/README.md)). |
| `docs/SHAP_EXPLANATION_PROTOCOL.md` | Specification for top-10 signed SHAP extraction and schema alignment. |
| `data/reference_synthetic.csv` | 5,000-row synthetic reference dataset used for offline/CI pipeline checks. |
| `models/` | Saved trained model bundles (`traditional_ensemble.joblib`, `dl_ensemble.pt`). |
| `logs/dl_training.log` | Saved DL training log artifact. |
| `reports/aci_iot_2023/` | Real ACI-IoT-2023 metrics, splits, manifests, and pilot alerts ([`reports/aci_iot_2023/README.md`](reports/aci_iot_2023/README.md)). |
| `reports/archive_historical_ton_iot/` | Archived historical TON_IoT evaluation outputs. |
| `requirements.txt` | Workstream-specific Python package requirements. |
| `run_setup.bat`, `run_audit.bat`, `run_traditional.bat`, `run_deep_learning.bat`, `run_pilot.bat`, `run_all.bat` | Windows batch wrappers invoking `src.*` modules against a specified config file. |

## Pipeline Interaction Flow
1. `src.audit_datasets` inspects input CSVs for row counts, class balance, missing/infinite values, and suspicious identifier columns.
2. `src.data_loader` + `src.preprocessing` apply bounded stratified sampling, train-only `ColumnTransformer` fitting, 80/20 splitting, and `split_manifest.json` generation.
3. `src.train_traditional` and `src.train_dl` train both 3-model ensembles, persist class probability matrices (`.npz`), compute Hard and Soft Voting metrics, and run McNemar + paired bootstrap inference.
4. `src.export_pilot` + `src.explainability` + `src.validate_alerts` export 20 stratified paired alerts per family (plus `_hard.json` / `_soft.json`) and validate against `contracts/alert_schema_v1.json`.
5. `src.leakage_audit` verifies zero flow overlap between training and pilot/test sets.

## Execution
```bash
cd detection/workstream
python -m src.run_all --config config/reference.json
```
Or run individual stages on Windows:
```powershell
.\run_audit.bat config\reference.json
.\run_traditional.bat config\reference.json
.\run_deep_learning.bat config\reference.json
.\run_pilot.bat config\reference.json
```
