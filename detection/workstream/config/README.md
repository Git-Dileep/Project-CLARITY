# `detection/workstream/config/` — Workstream Configurations

## Purpose
Stores JSON configuration profiles consumed by `WorkstreamConfig.load()` in `detection/workstream/src/config.py`.

## Files
| File | Target Dataset | Description |
| :--- | :--- | :--- |
| `dataset_template.json` | Real ACI-IoT-2023 (`is_synthetic: false`) | Template profile pointing to `input_data/aci_2023/*.csv` with `max_rows_per_class: 50000`, `drop_columns` exclusions, and full ML/DL hyperparameters (`epochs: 15`, `cnn_channels: 64`). |
| `reference.json` | Synthetic Reference (`is_synthetic: true`) | Lightweight CPU-friendly profile (`epochs: 5`, `cnn_channels: 32`) writing outputs to `reports/reference_synthetic`. |

## Relationships
* Loaded via `--config <path>` by `src.run_all`, `src.train_traditional`, `src.train_dl`, and `src.export_pilot`.
* See `outputs/project-clarity.ipynb` for the Kaggle GPU configuration (`kaggle_aci_2023.json`) generated at runtime.
