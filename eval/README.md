# `eval/` — Rubric v0 Scoring, LLM Judge & Results Aggregation

## Purpose
Implements Rubric v0 claim-level evaluation, automated LLM-as-a-Judge scoring, judge calibration validation, and upstream detection benchmark table synthesis.

## Files & Key Symbols
| File | Key Classes / Functions | Role |
| :--- | :--- | :--- |
| `rubric_v0.md` | Specification | Defines Reference Evidence Set $E$, 5 mutually exclusive claim labels with tie-break hierarchy (`FABRICATED > CONTRADICTED > UNSUPPORTED > FULL | PARTIAL`), 4 metrics (`Groundedness`, `Faithfulness`, `Fabrication Rate`, `Hallucination Rate`), and the Completeness Identity (`sum = 1.0`). |
| `score_reports.py` | `AtomicClaim`, `MetricScores`, `apply_tie_break()`, `calculate_metrics()`, `evaluate_claim_llm()`, `evaluate_report()` | Decomposes report text into atomic claims, scores each against evidence via Groq `llama-3.1-8b-instant` (with deterministic heuristic fallback if API is unavailable), and computes Rubric v0 metrics. |
| `validate_judge.py` | `main()` | Calibrates `evaluate_claim_llm()` on 10 hand-crafted test claims (4 `FULL`, 3 `UNSUPPORTED`, 3 `CONTRADICTED`); verifies >= 80% agreement (10/10 achieved). |
| `build_results.py` | `run_evaluation_and_build_tables()` | Reads `detection/workstream/reports/aci_iot_2023/{,dl/}results/run_manifest.json` and writes the formatted comparison table to `outputs/eval_results.md`. |

## Dependencies & Interactions
* Depends on `groq` (optional live judge; heuristic fallback offline) and `tests/test_scoring.py`.
* Consumes `run_manifest.json` from `detection/workstream/` and outputs `outputs/eval_results.md`.

## Execution
```bash
python eval/validate_judge.py
python eval/build_results.py
```
