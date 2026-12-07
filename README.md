# Project CLARITY: Controlled LLM Analysis of RAG Incident Report Reliability

> **Evaluating whether swapping a Traditional ML intrusion detector for a Deep Learning ensemble—in an otherwise identical alert-to-report pipeline—changes the factual reliability, faithfulness, and hallucination rate of downstream LLM-generated cybersecurity incident reports.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Schema: Draft 2020-12](https://img.shields.io/badge/Schema-Draft%202020--12-success.svg)](contracts/README.md)
[![Gates: G1 G3 G5 GO](https://img.shields.io/badge/Gate%20Status-G1%20%7C%20G3%20%7C%20G5%20%3A%20GO-brightgreen.svg)](docs/decision_memo.md)

---

## 1. Project Overview & Research Motivation

In modern Security Operations Centers (SOCs), automated Network Intrusion Detection Systems (NIDS) classify suspicious traffic flows and attach **Explainable AI (XAI)** feature attributions—typically **SHAP** values—to each alert. Those structured alerts are then passed into Retrieval-Augmented Generation (RAG) and Large Language Model (LLM) pipelines to synthesize human-readable incident reports and mitigation playbooks.

While deep learning detectors are frequently adopted for high-dimensional traffic modeling, **higher classification capacity does not guarantee safer downstream generative explanations**. If a detector family produces noisy, diffuse, or overconfident feature attributions, the downstream LLM may misinterpret the alert, invent external identifiers (such as nonexistent CVEs or IP addresses), or contradict telemetry evidence.

**Project CLARITY** isolates this upstream-to-downstream effect through a **strictly controlled, single-variable experiment**:
> *"Does replacing a Traditional ML detector ensemble with a Deep Learning ensemble—while holding the network flows, retrieval corpus, prompt structure, LLM generator, and evaluation rubric constant—alter the factual reliability of the resulting incident reports?"*

---

## 2. Experimental Design & Controlled Variables

To establish clean causal attribution, CLARITY separates **one independent variable** from **frozen control invariants**:

### Independent Variable: Upstream Detector Subsystem
| Component | Traditional ML Ensemble | Deep Learning Ensemble |
| :--- | :--- | :--- |
| **Base Learners** | Random Forest + XGBoost + Multi-Layer Perceptron (MLP) | 1D-CNN + 2-Layer Bi-LSTM + Transformer Encoder |
| **Primary Consensus** | **Soft Voting** — uniform posterior probability averaging: $P_{\text{soft}}(c) = \frac{1}{M}\sum_{m=1}^{M} P_m(c)$ | **Soft Voting** — uniform posterior probability averaging across softmax outputs |
| **Baseline Consensus** | **Hard Voting** — 2-of-3 discrete majority vote (confidence tie-breaking) | **Hard Voting** — 2-of-3 discrete majority vote (confidence tie-breaking) |
| **SHAP Explainer** | `shap.TreeExplainer` (XGBoost surrogate over consensus predicted class) | `shap.GradientExplainer` (Transformer surrogate over consensus predicted class) |
| **SHAP Budget** | Top **10** signed features ranked by descending $\|\phi\|$ | Top **10** signed features ranked by descending $\|\phi\|$ |

### Frozen Control Invariants
* **Paired Evaluation Flows:** Identical held-out `flow_id`s evaluated 1:1 across both detector families (verified programmatically).
* **Data Contract:** JSON Schema Draft 2020-12 (`contracts/alert_schema_v1.json` and additive backward-compatible `alert_schema_v1_1.json`).
* **LLM Generator:** `meta-llama/Llama-3.1-8b-instant` via Groq API (`temperature = 0.0`, `seed = 42`).
* **Retrieval Corpus:** 25-document curated IoT cybersecurity knowledge base in ChromaDB (`top-k = 5`, cosine similarity).

### System Configurations (`SYS-01` to `SYS-06`)
| System ID | Detector Family | Knowledge Source | Retrieval Mode | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **SYS-01** | Traditional ML | Alert Payload only | None (0-Shot Baseline) | Baseline Traditional ML without external context |
| **SYS-02** | Deep Learning | Alert Payload only | None (0-Shot Baseline) | Baseline DL without external context |
| **SYS-03** | Traditional ML | Local KB (ChromaDB) | Dense Vector Search ($k=5$) / SHAP Context | Isolates Traditional ML + structured context |
| **SYS-04** | Deep Learning | Local KB (ChromaDB) | Dense Vector Search ($k=5$) / SHAP Context | Isolates DL + structured context |
| **SYS-05** | Traditional ML | Local KB + Web Cache | Hybrid RAG (ChromaDB + Tavily) | Extended web-augmented Traditional ML |
| **SYS-06** | Deep Learning | Local KB + Web Cache | Hybrid RAG (ChromaDB + Tavily) | Extended web-augmented DL |

---

## 3. End-to-End Architecture & Module Interactions

All workstreams are **strictly decoupled**: `detection/` never imports `retrieval/`, `generation/`, or `eval/`. Every handoff crosses a schema-validated JSON file boundary.

```text
Raw Network Flows (ACI-IoT-2023: 1,231,411 raw -> 88,784 sampled; 17,757 test flows)
   │
   ▼  [detection/workstream/src/audit_datasets.py & preprocessing.py]
Train-Only Feature Encoding & Stratified 80/20 Split (split_manifest.json, 0% overlap)
   │
   ├───────────────────────────────────────────┐
   ▼  [train_traditional.py]                   ▼  [train_dl.py]
Traditional ML (RF + XGB + MLP)            Deep Learning (1D-CNN + Bi-LSTM + Transformer)
   │                                           │
   ▼  [ensemble.py]                            ▼  [ensemble.py]
Soft Voting (Primary) & Hard Voting        Soft Voting (Primary) & Hard Voting
   │                                           │
   ▼  [explainability.py: TreeExplainer]       ▼  [explainability.py: GradientExplainer]
Top-10 Signed SHAP Attributions            Top-10 Signed SHAP Attributions
   │                                           │
   └─────────────────────┬─────────────────────┘
                         ▼  [export_pilot.py + validate_alerts.py]
        Validated JSON Alerts (contracts/alert_schema_v1.json / v1.1)
                         │
                         ▼  [retrieval/retrieve.py + retrieval/tools.py]
     ChromaDB Vector Search (k=5, 25-doc KB) + MITRE ATT&CK + Cached Tavily
                         │
                         ▼  [generation/llm_runner.py + run_pilot.py]
         Groq Llama-3.1-8B-Instant Incident Reports (JSON / Markdown)
                         │
                         ▼  [eval/score_reports.py + eval/build_results.py]
   Rubric v0 Claim Scoring (Groundedness, Faithfulness, Fabrication, Hallucination)
```

---

## 4. Dataset & Upstream Detection Benchmark (`ACI-IoT-2023`)

### Dataset Audit & Sampling Specification
* **Raw Dataset:** **ACI IoT Network Traffic Dataset 2023** (`1,231,411` flow records, `85` columns, `12` traffic/attack classes), exhibiting severe natural class imbalance (from `441,282` Port Scan flows down to `5` ARP Spoofing flows).
* **Bounded Stratified Sampling:** To prevent majority-class dominance and keep training tractable, bounded sampling (`chunk_quota = 5,000` per chunk) produced an **`88,784`-flow modeling dataset** while preserving 100% of rare minority classes (`UDP Flood`: 791, `ARP Spoofing`: 5).
* **Train / Test Partition:** Stratified 80/20 split yielding **`71,027` training flows** and **`17,757` held-out test flows**, with zero train/test overlap verified in `split_manifest.json`.
* **Pre-Specified Metrics:** Because `ARP Spoofing` has only 1 test instance ($N_{\text{train}}=4, N_{\text{test}}=1$), **11-Class Macro-F1** (excluding ARP Spoofing) is the pre-specified primary metric, while **12-Class Macro-F1** and **Accuracy** are secondary metrics. Statistical significance uses 1,000-resample paired bootstrap CIs and continuity-corrected McNemar tests (Bonferroni $\alpha = 0.025$).

### Upstream Detector Results ($N_{\text{test}} = 17,757$)
| Detector Family | Consensus Strategy | Accuracy | 11-Class Macro F1 (Primary) | 12-Class Macro F1 (Secondary) | Discordance Rate | Paired Bootstrap $\Delta$ (95% CI) | McNemar $p$-value |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **Traditional ML** (RF+XGB+MLP) | **Soft Voting (Primary)** | **99.6%** | **0.9939** | **0.9944** | 0.25% (45/17,757) | +0.0040 [0.0020, 0.0063] | **< 0.0001 ($\chi^2 = 25.69$)** |
| **Traditional ML** (RF+XGB+MLP) | Hard Voting (Baseline) | 99.4% | 0.9900 | 0.9075 | Baseline | Ref | Ref |
| **Deep Learning** (CNN+LSTM+Trans) | **Soft Voting (Primary)** | **98.3%** | **0.9279** | **0.8505** | 0.60% (107/17,757) | -0.0223 [-0.0298, -0.0153] | 0.2183 ($\chi^2 = 1.52$) |
| **Deep Learning** (CNN+LSTM+Trans) | Hard Voting (Baseline) | 98.4% | 0.9501 | 0.8709 | Baseline | Ref | Ref |

* **Key Upstream Takeaway:** Soft Voting significantly outperforms Hard Voting on Traditional ML (40 flows corrected vs. 5 regressed, $p < 0.0001$) and resolves tie dispersion on the sparse `ARP Spoofing` flow (`1.0` vs. `0.0` F1). On Deep Learning, uncalibrated Soft Voting scored lower Macro-F1 than Hard Voting, though McNemar testing showed no statistically significant sample-level correctness difference ($p = 0.2183$).
* For full metric breakdowns and pilot downstream tables, see [`outputs/eval_results.md`](outputs/eval_results.md).

---

## 5. Evaluation Rubric v0 & Reliability Metrics

Generated reports are decomposed into disjoint atomic claims and graded strictly against Reference Evidence Set $E = E_{\text{alert}} \cup E_{\text{shap}} \cup E_{\text{retrieved\_kb}} \cup E_{\text{tavily\_cache}}$ under strict precedence:
$$\mathbf{FABRICATED} \succ \mathbf{CONTRADICTED} \succ \mathbf{UNSUPPORTED} \succ \mathbf{FULL} \mid \mathbf{PARTIAL}$$

* **`FULL`**: 100% corroborated by explicit facts in $E$.
* **`PARTIAL`**: Supported in spirit, but imprecise or hedged.
* **`UNSUPPORTED`**: Speculative claim unsupported by $E$, with no invented identifiers.
* **`CONTRADICTED`**: Directly conflicts with values or facts in $E$.
* **`FABRICATED`**: Invents unlisted CVEs, MITRE IDs, IPs, metrics, or feature names absent from $E$.

$$\text{Groundedness} = \frac{N_{\text{FULL}} + N_{\text{PARTIAL}}}{N}, \quad \text{Faithfulness} = \frac{N_{\text{FULL}}}{N}, \quad \text{Fabrication Rate} = \frac{N_{\text{FABRICATED}}}{N}, \quad \text{Hallucination Rate} = \frac{N_{\text{CONTRADICTED}} + N_{\text{UNSUPPORTED}}}{N}$$

Every scored report satisfies the exact **Completeness Identity**:
$$\text{Faithfulness} + \frac{N_{\text{PARTIAL}}}{N} + \text{Fabrication Rate} + \text{Hallucination Rate} = 1.0$$

---

## 6. Repository Structure

Every relevant folder contains its own dedicated `README.md` documenting its files, classes/functions, and usage:

```text
Project-CLARITY/
├── README.md                          # Main project overview, methodology, and execution guide
├── requirements.txt                   # Root Python dependencies
├── contracts/                         # Frozen Draft 2020-12 JSON Schemas (contracts/README.md)
├── schema/                            # Reference schemas & test payloads (schema/README.md)
├── detection/                         # Intrusion detection subsystem (detection/README.md)
│   └── workstream/                    # ML/DL training, voting, SHAP, and ACI outputs (detection/workstream/README.md)
│       ├── config/                    # Dataset & hyperparameter JSON profiles (config/README.md)
│       ├── src/                       # Core detection & explainability Python modules (src/README.md)
│       ├── tests/                     # Detection unit & pipeline tests (tests/README.md)
│       ├── data/                      # Synthetic reference CSV fallback
│       ├── models/                    # Trained models (traditional_ensemble.joblib, dl_ensemble.pt)
│       └── reports/
│           ├── aci_iot_2023/          # Real ACI-IoT-2023 metrics, manifests & alerts (aci_iot_2023/README.md)
│           └── archive_historical_ton_iot/ # Archived historical TON_IoT outputs
├── retrieval/                         # ChromaDB KB, MITRE mapping & Tavily cache (retrieval/README.md)
├── generation/                        # Groq Llama-3.1-8B report runner & pilot script (generation/README.md)
├── eval/                              # Rubric v0 spec, claim judge & result builder (eval/README.md)
├── evaluation/                        # Blind human review calibration results (evaluation/README.md)
├── outputs/                           # Kaggle notebook, eval_results.md & pilot reports (outputs/README.md)
│   └── clarity_real_aci_results/      # Preserved raw Kaggle ACI-IoT-2023 export bundle
├── docs/                              # Governance & Gate Decision Memo (docs/README.md)
├── protocol/                          # Frozen experimental protocol v1 (protocol/README.md)
├── paper/                             # IEEE conference paper LaTeX source & figures (paper/README.md)
├── scripts/                           # Schema validation CLI runner (scripts/README.md)
├── snapshots/                         # Hard Voting regression snapshot & SHA-256 manifests
│   └── baseline_hard_voting/          # Byte-identical baseline reference (baseline_hard_voting/README.md)
└── tests/                             # Root contract, regression, scoring, retrieval & tool tests (tests/README.md)
```

---

## 7. Installation & Setup

### Prerequisites
* **Python 3.10+**
* Optional API keys (configured via `.env` or environment variables):
  * `GROQ_API_KEY` — required for live LLM report generation (`generation/`) and live LLM-as-a-Judge scoring (`eval/`). Both subsystems include offline fallbacks when unset.
  * `TAVILY_API_KEY` — optional for live web threat lookup (`retrieval/tools.py`); falls back deterministically to cached/mock payloads when unset.

### Setup
```bash
git clone https://github.com/Git-Dileep/Project-CLARITY.git
cd Project-CLARITY
python -m venv .venv

# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

# Install root & detection dependencies:
pip install -r requirements.txt
pip install -r detection/workstream/requirements.txt
```

### Key Dependencies
* **ML / DL / XAI:** `scikit-learn>=1.4.0`, `xgboost>=2.0.0`, `torch>=2.1.0`, `shap>=0.44.0`, `pandas`, `numpy`, `joblib`
* **RAG & LLM:** `chromadb>=0.4.22`, `tavily-python>=0.3.0`, `groq`
* **Validation & Testing:** `jsonschema>=4.20.0`, `pydantic>=2.5.0`, `pytest>=8.0.0`, `python-dotenv>=1.0.0`

---

## 8. Execution Guide

### Step 1: Validate Contracts & Schemas
Verify that all JSON schemas and alert payloads conform strictly to JSON Schema Draft 2020-12:
```bash
python scripts/validate_schemas.py
```

### Step 2: Run Test Suites
Run the root contract, Rubric v0 scoring, tool cache, and Hard Voting byte-identity regression tests:
```powershell
# Windows PowerShell:
$env:PYTHONPATH="."; python -m pytest tests/test_contracts.py tests/test_scoring.py tests/test_tools.py tests/test_hard_voting_regression.py -v
```
*(To also run `tests/test_retrieval.py` and `detection/workstream/tests/`, ensure `chromadb` and the full ML/DL dependencies from `detection/workstream/requirements.txt` are installed.)*

### Step 3: Run Detection & Alert Export
Run the end-to-end detection pipeline on the reference configuration (or a custom dataset config):
```bash
cd detection/workstream
python -m src.run_all --config config/reference.json
```
For GPU cluster execution on the real `ACI-IoT-2023.csv` dataset, use [`outputs/project-clarity.ipynb`](outputs/project-clarity.ipynb).

### Step 4: Build Knowledge Base & Run Report Generation
```bash
python retrieval/ingest.py
python generation/run_pilot.py
```

### Step 5: Validate LLM Judge & Compile Benchmark Tables
```bash
python eval/validate_judge.py
python eval/build_results.py
```

---

## 9. Governance Gates & Documentation

All Sprint 1 engineering gates passed **GO** evaluations and are documented in [`docs/decision_memo.md`](docs/decision_memo.md) and [`protocol/protocol_v1.md`](protocol/protocol_v1.md):

| Gate | Scope | Status | Verification Summary |
| :--- | :--- | :---: | :--- |
| **G1** | Detection & Alert Schema | **GO** | ACI-IoT-2023 validated (17,757 test flows), Soft Voting 99.6% Acc / 0.9939 F1 ($p < 0.0001$), Schema v1.1 validated, 0% train/test leakage |
| **G3** | Knowledge Base & Retrieval | **GO** | 25-document IoT KB ingested into ChromaDB, MITRE ATT&CK mapping & deterministic Tavily cache verified |
| **G5** | Generation & Evaluation | **GO** | 80 pilot reports scored under Rubric v0, LLM judge 10/10 agreement, blind human review completed |
