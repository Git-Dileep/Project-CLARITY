# `protocol/` — Experimental Protocol Specification

## Purpose
Defines the frozen experimental design, controlled invariants, evaluation metrics, statistical inference rules, and gate criteria for Project CLARITY.

## Files
| File | Description |
| :--- | :--- |
| `protocol_v1.md` | Frozen experimental protocol (`PROTOCOL-V1`) specifying the single independent variable (detector family), fixed invariants (`Llama-3.1-8b-instant`, `temperature=0.0`, `seed=42`, `top-k=5`, `top-10` SHAP), primary/secondary ACI-IoT-2023 metrics (11-class vs. 12-class Macro-F1, paired bootstrap, McNemar test), Rubric v0 downstream metrics, and Gates G1/G3/G5. |

## Relationships
* Governs experimental constants in `detection/workstream/src/config.py`, `retrieval/retrieve.py`, `generation/llm_runner.py`, and `eval/rubric_v0.md`.
* Any structural change requires versioned review (`v2`, `v3`).
