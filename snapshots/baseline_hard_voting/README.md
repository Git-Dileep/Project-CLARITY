# `snapshots/baseline_hard_voting/` — Hard Voting Regression Snapshot

## Purpose
Preserves the frozen Hard Voting baseline outputs and SHA-256 checksums for ACI-IoT-2023 so Soft Voting additions can be verified as strictly non-breaking.

## Contents
| Path | Description |
| :--- | :--- |
| `manifest.json` | Expected SHA-256 hashes and byte sizes for every baseline alert, metric, and split artifact. |
| `checksums.sha256` | Standard SHA-256 checksum list. |
| `pilot_traditional_alerts.json`, `pilot_dl_alerts.json` | Frozen 20-alert baseline JSON payloads. |
| `traditional_*`, `dl/*`, `audit_summary.md`, `data_audit.json`, `label_counts.csv`, `split_manifest.json` | Frozen baseline metrics, predictions, and split manifests. |

## Verification
Verified by `tests/test_hard_voting_regression.py` (`test_baseline_snapshot_exists`, `test_pilot_alerts_byte_identity`):
```bash
python -m pytest tests/test_hard_voting_regression.py -v
```
