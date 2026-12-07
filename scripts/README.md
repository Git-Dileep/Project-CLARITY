# `scripts/` — Automation & Schema Validation Scripts

## Purpose
Contains repository-level verification scripts for validating JSON Schema contracts and exported alert payloads.

## Files
| File | Key Functions | Description |
| :--- | :--- | :--- |
| `validate_schemas.py` | `load_schema()`, `validate_file_against_schema()`, `validate_semantics()`, `validate_cross_detector_consistency()`, `run_full_validation()`, `main()` | Validates `contracts/*.json` schemas against Draft 2020-12, checks example and exported alert payloads, verifies monotonic SHAP ranking, and checks cross-detector flow-ID parity. |

## Interactions & Dependencies
* Depends on `jsonschema` (`Draft202012Validator`).
* Reads schemas from `contracts/` and `schema/` and validates alert payloads produced by `detection/workstream/src/export_pilot.py`.

## Execution
```bash
python scripts/validate_schemas.py
```
