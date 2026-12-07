# `generation/` — LLM Incident Report Generation

## Purpose
Generates structured cybersecurity incident reports from alert payloads using Groq's `llama-3.1-8b-instant` model at deterministic/low-temperature settings.

## Files & Functions
| File | Key Functions | Role |
| :--- | :--- | :--- |
| `llm_runner.py` | `generate_incident_report(alert_data, retrieval_data=None, system_id="SYS-01")` | Formats alert and optional retrieval context into a strict JSON-mode prompt (`temperature=0.0`, `max_tokens=4096`) returning `incident_summary`, `severity_assessment`, `top_risk_factors`, and `mitigation_recommendations`. Requires `GROQ_API_KEY`. |
| `run_pilot.py` | `load_alerts()`, `generate_report()`, `format_alert_prompt()`, `main()` | Batch runner across `SYS-01`..`SYS-04` loading `detection/workstream/reports/aci_iot_2023/pilot_{traditional,dl}_alerts.json` (first 20 alerts each) and writing Markdown reports to `outputs/pilot_reports/` (with offline fallback if `GROQ_API_KEY` is unset). |
| `sample_reports.json` | 5 sample report payloads | Initial Sprint 1 sample report records referenced by `evaluation/human_eval.md`. |

## Dependencies & Interactions
* Depends on `groq` and `GROQ_API_KEY`.
* Reads alert exports produced by `detection/workstream/src/export_pilot.py`.
* Outputs reports to `outputs/pilot_reports/` for scoring by `eval/score_reports.py`.

## Execution
```bash
python generation/run_pilot.py
```
