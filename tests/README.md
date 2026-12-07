# `tests/` — Root Test Suite

## Purpose
Contains repository-wide unit, contract, regression, retrieval, and scoring tests covering all Project CLARITY subsystems outside `detection/workstream/tests/`.

## Files
| File | What It Tests |
| :--- | :--- |
| `test_contracts.py` | Verifies `contracts/*.json` schemas exist and pass `Draft202012Validator.check_schema()`. |
| `test_hard_voting_regression.py` | Verifies byte-for-byte SHA-256 identity between `snapshots/baseline_hard_voting/` and live ACI Hard Voting pilot alerts. |
| `test_scoring.py` | Verifies `eval/score_reports.py` metric math, zero-claim safety, Completeness Identity (`sum = 1.0`), tie-break precedence, `schema/examples/` validation, and mock report evaluation. |
| `test_retrieval.py` | Verifies `retrieval/retrieve.py::retrieve_for_alert()` returns `top_k` chunks and writes `retrieval/logs/retrieval.log` (requires `chromadb`). |
| `test_tools.py` | Verifies `retrieval/tools.py` MITRE ATT&CK mapping and Tavily cache hit/miss determinism. |

## Execution
```bash
# Run core contract, scoring, regression, and tool tests:
$env:PYTHONPATH="."; python -m pytest tests/test_contracts.py tests/test_scoring.py tests/test_tools.py tests/test_hard_voting_regression.py -v

# Run full suite (when chromadb is installed):
$env:PYTHONPATH="."; python -m pytest tests/ -v
```
