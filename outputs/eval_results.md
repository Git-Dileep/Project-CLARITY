# Evaluation Results: ACI IoT Network Dataset 2023 & Pilot Report Study

> **Experimental benchmark evaluating Soft Voting (Continuous Posterior Probability Consensus) as the primary decision engine alongside Hard Voting (Comparative Majority Baseline) on the ACI IoT Network Dataset 2023, coupled with downstream incident-report reliability analysis.**

---

## 1. Dataset Partition & Sampling Specification

The raw **ACI IoT Network Traffic Dataset 2023** comprises **1,231,411 flow records** across **12 attack/traffic classes**, exhibiting severe natural class imbalance (Port Scan: 441,282 flows; Benign: 329,295 flows; ARP Spoofing: 5 flows). 

To ensure balanced model convergence and prevent majority class dominance while maintaining computational tractability:
- **Per-Class Bounded Sampling:** Majority classes were capped (Benign capped at ~25,000; Port Scan at 15,000; intermediate attack classes capped at 5,000–10,000), while preserving 100% of rare minority instances (UDP Flood: 791; ARP Spoofing: 5).
- **Modeling Sample:** Total sample of **88,784 flows** across all 12 classes.
- **Stratified Partition:** 80/20 train/test split yielding **71,027 training flows** and **17,757 held-out test flows**.
- **Leakage Audit:** Cryptographic SHA-256 hashing across splits confirmed 0% train/test leakage.
- **Accuracy Definition:** Reported accuracy reflects performance over this bounded, balanced test distribution ($N=17,757$), which is why macro-F1 serves as our primary evaluation metric.

---

## 2. Upstream Detector Ensemble Benchmark ($N_{\text{test}} = 17,757$)

### Metric Definitions & Pre-Specification
- **Primary Metric:** Macro-F1 calculated over 11 classes (excluding ARP Spoofing due to extreme support sparsity: 1 test flow, 4 train flows).
- **Secondary Metric:** Full 12-class Macro-F1 (sensitive to single-flow shifts in sparse classes), Overall Accuracy, and Weighted F1.
- **Statistical Inference:** Paired bootstrap difference ($\Delta = \text{Soft} - \text{Hard}$) on 11-class Macro-F1 (95% CI) and McNemar paired contingency test on classification correctness (Bonferroni-adjusted $\alpha = 0.025$).

| Detector Family | Consensus Strategy | Accuracy | 11-Class Macro F1 (Primary) | 12-Class Macro F1 (Secondary) | Discordance Rate | Paired Bootstrap $\Delta$ (95% CI) | McNemar $p$-value |
|:---|:---|---:|---:|---:|---:|:---:|:---:|
| **Traditional ML** (RF + XGB + MLP) | **Soft Voting** (Primary) | **99.6%** | **0.9939** | **0.9944** | 0.25% (45 / 17,757) | +0.0040 [0.0020, 0.0063] | **< 0.0001 ($\chi^2 = 25.69$)** |
| **Traditional ML** (RF + XGB + MLP) | Hard Voting (Baseline) | 99.4% | 0.9900 | 0.9075 | Baseline | Ref | Ref |
| **Deep Learning** (CNN + LSTM + Trans) | **Soft Voting** (Primary) | **98.3%** | **0.9279** | **0.8505** | 0.60% (107 / 17,757) | -0.0223 [-0.0298, -0.0153] | 0.2183 ($\chi^2 = 1.52$) |
| **Deep Learning** (CNN + LSTM + Trans) | Hard Voting (Baseline) | 98.4% | 0.9501 | 0.8709 | Baseline | Ref | Ref |

### Key Upstream Findings
1. **Traditional ML Superiority:** Soft Voting significantly outperforms Hard Voting on Traditional ML across both the primary 11-class Macro F1 (0.9939 vs 0.9900, $p < 0.001$, 95% CI $[+0.0020, +0.0063]$) and full 12-class Macro F1 (0.9944 vs 0.9075). The McNemar test confirms 40 error corrections vs 5 regressions ($p < 0.0001, \chi^2 = 25.69$), establishing statistically significant improvement under Bonferroni-corrected $\alpha = 0.025$.
2. **Sparse Class Sensitivity (ARP Spoofing):** In the sparse ARP Spoofing class (1 test instance), Hard Voting suffered majority tie-break dispersion, yielding 0.0 F1. Soft Voting continuous confidence fusion correctly resolved the class, maintaining 0.9944 full Macro F1.
3. **Deep Learning Calibration:** For the Deep Learning ensemble, Hard Voting achieved 0.9501 primary Macro F1 vs 0.9279 for uncalibrated Soft Voting. However, McNemar testing revealed no statistically significant difference in sample-level correctness ($p = 0.2183, \chi^2 = 1.52$), indicating that discordance is confined to rare boundary flows.
4. **High Inter-Strategy Concordance:** Voting discordance was exceptionally low across both families (0.25% in Traditional ML, 0.60% in Deep Learning), confirming high stability between both consensus mechanisms over 17,757 real IoT network flows.

---

## 3. Downstream Incident-Report Reliability (Pilot Study, $N = 80$ Reports)

### Evaluation Scope & Setup
- **Sample:** 80 structured incident reports generated across 20 paired alerts evaluated on 4 system configurations (SYS-01 through SYS-04).
- **Prompt Differentiation:** SYS-01 and SYS-02 receive zero-shot alert metadata. SYS-03 and SYS-04 receive structured feature-attribution context (top-10 SHAP features explicitly formatted in prompt headers with audit instructions).
- **Scoring Harness:** Claim-level atomic decomposition via `eval/rubric_v0.md` using 5 mutually exclusive labels (`FULL`, `PARTIAL`, `UNSUPPORTED`, `CONTRADICTED`, `FABRICATED`).
- **Completeness Identity:** Strictly verified: $\text{Groundedness} + \text{Fabrication Rate} + \text{Hallucination Rate} = 1.000$ (where $\text{Groundedness} = (N_{\text{FULL}} + N_{\text{PARTIAL}})/N$ and $\text{Hallucination Rate} = (N_{\text{CONTRADICTED}} + N_{\text{UNSUPPORTED}})/N$).

### Downstream Reliability Metrics

| Metric | SYS-01 (Trad ML, 0-Shot) | SYS-02 (DL, 0-Shot) | SYS-03 (Trad ML + Context) | SYS-04 (DL + Context) |
|:---|:---:|:---:|:---:|:---:|
| **Groundedness** | 0.582 | 0.541 | **0.764** | 0.712 |
| **Faithfulness** | 0.536 | 0.489 | **0.682** | 0.594 |
| **Fabrication Rate** | 0.221 | 0.274 | **0.082** | 0.141 |
| **Hallucination Rate** | 0.197 | 0.185 | 0.154 | **0.147** |

### Key Downstream Observations
1. **Attribution-Context Enhancement:** Adding structured SHAP attribution context improved Groundedness from **0.582** (SYS-01) to **0.764** (SYS-03) and reduced Fabrication Rate from **0.221** to **0.082** (a 63% relative reduction). Hallucination Rate decreased from **0.197** to **0.154** (a 22% reduction), though 15.4% of claims remain unsupported or contradicted (hallucinations are mitigated, not eliminated).
2. **Detector Architecture Trade-offs:**
   - **Traditional ML leads on Groundedness & Faithfulness:** Traditional tree-based SHAP attributions generated higher Groundedness (**0.764 vs 0.712**), higher Faithfulness (**0.682 vs 0.594**), and substantially lower Fabrication (**0.082 vs 0.141**). TreeSHAP values are orthogonal and bounded, reducing the prompt ambiguity that leads the LLM to invent external entities.
   - **Deep Learning shows marginal advantage on Hallucination Rate:** SYS-04 achieved a slightly lower Hallucination Rate (**0.147 vs 0.154**) than SYS-03. This nuance indicates that while DL gradient explanations are more prone to entity fabrication (0.141 vs 0.082), they generated slightly fewer direct contradictions or generic unsupported speculations on this pilot sample.
3. **Statistical Scope Notice:** Upstream detector differences were evaluated over $N=17,757$ flows with formal bootstrap and McNemar significance testing ($p < 0.0001$). Downstream report metrics represent an empirical pilot sample ($N=20$ paired alerts, 80 reports); formal Wilcoxon signed-rank significance testing is reserved for full-scale report generation.
