# `schema/` — Reference Schemas & Example Payloads

## Purpose
Stores reference copies of the alert schemas alongside concrete valid example JSON payloads used by automated scoring and contract unit tests.

## Contents
| Path | Description |
| :--- | :--- |
| `alert_schema_v1.json` | Reference Draft 2020-12 alert schema (v1.0). |
| `alert_schema_v1_1.json` | Reference Draft 2020-12 alert schema (v1.1 with dual-voting fields). |
| `examples/alert_trad_example.json` | Sample Traditional ML (`TreeExplainer`) alert payload matching `alert_schema_v1.json`. |
| `examples/alert_dl_example.json` | Sample Deep Learning (`GradientExplainer`) alert payload matching `alert_schema_v1.json`. |

## Interactions & Dependencies
* Directly validated by `tests/test_scoring.py::test_schema_validation`, which checks `schema/examples/*.json` against `schema/alert_schema_v1.json` using `jsonschema.Draft202012Validator`.
* Mirrors the frozen contracts in `contracts/`.

## Verification
```bash
python -m pytest tests/test_scoring.py -k test_schema_validation -v
```
