# `detection/workstream/tests/` — Detection Test Suite

## Purpose
Contains unit and pipeline integration tests verifying dataset auditing, data loading, preprocessing leakage guards, model training, ensemble Soft/Hard voting math, SHAP explainability, and alert contract compliance.

## Files
| File | What It Tests |
| :--- | :--- |
| `conftest.py` | Shared pytest fixtures (synthetic DataFrames, temporary workstream configs). |
| `test_audit.py` | `audit_datasets.py` CSV inspection and report generation. |
| `test_contract.py` | Alert payload validation against `contracts/alert_schema_v1.json` and `validate_alerts.py` semantic rules. |
| `test_data_loader.py` | Multi-CSV loading, SHA-256 deduplication, schema checks, and per-class sampling. |
| `test_explainability.py` | `get_top_10_attributions()` sorting/ranking and SHAP explainers. |
| `test_models.py` | `ensemble.py` Soft/Hard voting, class alignment assertion, discordance, McNemar test, paired bootstrap, and ML/DL model outputs. |
| `test_pipeline.py` | End-to-end `run_pipeline()` execution on synthetic data. |
| `test_preprocessing.py` | `FeaturePreprocessor` train-only fitting and zero train/test overlap checks. |

## Execution
Run from `detection/workstream/` (requires `pandas`, `scikit-learn`, `torch`, `xgboost`, `shap`, `pytest`):
```bash
python -m pytest tests/ -v
```
