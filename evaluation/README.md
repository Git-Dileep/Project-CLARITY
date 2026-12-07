# `evaluation/` — Blind Human Evaluation

## Purpose
Documents the manual blind human review conducted to calibrate and cross-check the automated Rubric v0 LLM judge.

## Files
| File | Description |
| :--- | :--- |
| `human_eval.md` | Per-sample blind review of 5 pilot reports from `generation/sample_reports.json` (`ALT-20261003-0001`..`0005`), reporting mean Groundedness (`0.73`), Faithfulness (`0.65`), Fabrication (`0.19`), Hallucination (`0.16`), and qualitative findings (label leakage and raw feature placeholders in early outputs). |

## Relationships
* Complements automated scoring in `eval/score_reports.py` and `eval/validate_judge.py`.
* Referenced in `docs/decision_memo.md` (Gate G5).
