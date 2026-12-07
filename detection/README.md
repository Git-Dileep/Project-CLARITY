# `detection/` — Intrusion Detection & Explainability Subsystem

## Purpose
Contains the upstream network intrusion detection workstream (`detection/workstream/`), which trains paired Traditional ML and Deep Learning detector ensembles, computes Soft and Hard Voting consensus predictions, extracts top-10 SHAP attributions, and exports schema-validated alert payloads.

## Structure
| Path | Description |
| :--- | :--- |
| `workstream/` | Active implementation, configs, trained models, ACI-IoT-2023 outputs, and tests. |

## Relationships
* **Upstream Input:** Network flow CSV datasets (e.g., ACI-IoT-2023 or synthetic reference fallback).
* **Downstream Contract:** Emits JSON alerts conforming to `contracts/alert_schema_v1.json` / `alert_schema_v1_1.json` without importing `retrieval/`, `generation/`, or `eval/`.

## Execution
See [`workstream/README.md`](workstream/README.md) for full CLI and batch execution instructions.
