# `contracts/` — Frozen JSON Schema Contracts

## Purpose
Defines the authoritative JSON Schema Draft 2020-12 interface contracts that decouple all Project CLARITY workstreams. No upstream detector imports downstream retrieval, generation, or evaluation code; modules communicate exclusively via payloads conforming to these schemas.

## Files
| File | Description |
| :--- | :--- |
| `alert_schema_v1.json` | Canonical v1.0 alert payload schema requiring `identity` (`alert_id`, `flow_id`, `detector_family`, `timestamp`, `dataset`, `split`), `prediction` (`predicted_label`, `confidence`, exactly 3 `base_learner_votes`), `shap_attribution` (exactly 10 ranked `top_features`), and `evaluation_metadata` (excluded from LLM prompts). |
| `alert_schema_v1_1.json` | Additive backward-compatible v1.1 extension adding optional dual-voting fields inside `prediction`: `voting_strategy`, `hard_pred`, `soft_pred`, `agreement`, `disagreement`, `model_predictions`, `model_confidences`, and `soft_probabilities`. |
| `report_schema_v1.json` | Standardizes LLM-generated incident reports (`system_id` enum `SYS-01`..`SYS-06`, `alert_id`, `flow_id`, `incident_summary`, `attack_mechanism`, `key_indicators`, `recommended_actions`, `raw_report_markdown`). |
| `retrieval_schema_v1.json` | Standardizes retrieved RAG context chunks (`alert_id`, `query`, `chunks[]` up to 10 items with `source`, `similarity_score`, `text`). |

## Interactions & Dependencies
* Validated by `.github/workflows/ci.yml` on every push/PR to `main`.
* Checked by `scripts/validate_schemas.py`, `tests/test_contracts.py`, and `detection/workstream/src/validate_alerts.py`.

## Verification
```bash
python scripts/validate_schemas.py
python -m pytest tests/test_contracts.py -v
```
