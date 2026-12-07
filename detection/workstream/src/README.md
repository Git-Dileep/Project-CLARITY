# `detection/workstream/src/` — Detection Source Modules

## Purpose
Contains all Python source modules implementing dataset auditing, preprocessing, Traditional ML and PyTorch DL training, Soft/Hard Voting consensus, statistical inference, SHAP attribution, alert export, and leakage verification.

## Modules & Key Symbols
| File | Key Classes / Functions | Role |
| :--- | :--- | :--- |
| `config.py` | `TraditionalConfig`, `DeepLearningConfig`, `ExplainabilityConfig`, `PilotConfig`, `WorkstreamConfig` | Dataclass-based JSON configuration loader/saver and path resolver. |
| `common.py` | `find_csvs()`, `sha256_file()`, `unique_files_by_content()`, `normalise_label()` | Shared CSV discovery, SHA-256 deduplication, and label cleanup helpers. |
| `synthetic_data.py` | `generate_synthetic_network_data()`, `save_synthetic_data()` | Deterministic 5,000-row, 6-class synthetic flow generator for offline testing. |
| `data_loader.py` | `load_dataset()`, `check_schema_compatibility()`, `unique_files_by_content()`, `normalize_label()` | Multi-CSV chunked loader with SHA-256 file deduplication, schema checks, and `max_rows_per_class` sampling. |
| `audit_datasets.py` | `inspect_single_file()`, `run_audit()` | Generates `data_audit.json`, `data_audit.csv`, `label_counts.csv`, and `audit_summary.md`. |
| `preprocessing.py` | `SplitData`, `FeaturePreprocessor`, `identify_columns()`, `prepare_data_and_splits()` | Train-only `StandardScaler` + `OneHotEncoder` pipeline, stratified 80/20 split, and `split_manifest.json` overlap guard. |
| `ensemble.py` | `LearnerVote`, `assert_class_alignment()`, `compute_majority_vote()`, `compute_ensemble_predictions()`, `compute_soft_voting_predictions()`, `compute_voting_discordance()`, `compute_mcnemar_test()`, `compute_paired_bootstrap_macro_f1()`, `compute_comprehensive_metrics()` | Hard Voting (2-of-3 with confidence tie-break), Soft Voting (uniform posterior mean), discordance, McNemar $\chi^2$/binomial test, 1,000-resample paired bootstrap CI, and 11/12-class metrics. |
| `train_traditional.py` | `train_traditional_models()`, `main()` | Trains Random Forest, XGBoost, and MLP; exports `.joblib`, `.npz` probabilities, Hard/Soft metrics, and `run_manifest.json`. |
| `train_dl.py` | `TabularFlowDataset`, `CNN1DModel`, `LSTMModel`, `TransformerModel`, `get_device()`, `train_single_dl_model()`, `evaluate_dl_model()`, `train_dl_models()`, `main()` | Trains PyTorch 1D-CNN, 2-layer Bi-LSTM, and Transformer Encoder with `AdamW` + early stopping; exports `.pt`, `.npz`, and `run_manifest.json`. |
| `explainability.py` | `get_top_10_attributions()`, `explain_traditional_tree()`, `explain_dl_gradient()` | Extracts top-10 signed SHAP features sorted by descending $|\phi|$ via `shap.TreeExplainer` (XGBoost) and `shap.GradientExplainer` (Transformer). |
| `export_pilot.py` | `select_stratified_pilot_indices()`, `format_alert_id()`, `build_alert_payload()`, `export_pilot_alerts()`, `main()` | Selects 20 stratified test flows, exports baseline and dual (`_hard.json`, `_soft.json`) alerts across identical `flow_id`s, and enforces blocking validation. |
| `validate_alerts.py` | `find_schema_path()`, `load_validator()`, `validate_alert_payload()`, `validate_alert_file()`, `main()` | Validates alert JSONs against `contracts/alert_schema_v1.json` plus semantic checks (monotonic SHAP, forbidden leakage feature names). |
| `leakage_audit.py` | `run_leakage_audit()`, `main()` | Verifies zero flow-ID intersection between training split and pilot/test alerts. |
| `run_all.py` | `run_pipeline()`, `main()` | Orchestrates end-to-end execution: audit $\rightarrow$ load/split $\rightarrow$ train Traditional & DL $\rightarrow$ export pilot $\rightarrow$ leakage audit. |

## Execution
Run from `detection/workstream/`:
```bash
python -m src.run_all --config config/reference.json
```
