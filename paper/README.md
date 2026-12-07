# `paper/` — IEEE Conference Paper & Figures

## Purpose
Contains the LaTeX source, bibliography, and architecture diagrams for the Project CLARITY IEEE conference paper.

## Contents
| File / Folder | Description |
| :--- | :--- |
| `main.tex` | IEEEtran conference paper manuscript covering methodology, ACI-IoT-2023 Soft vs. Hard Voting results, SHAP attribution analysis, and Rubric v0 downstream discussion. |
| `references.bib` | BibTeX bibliography entries cited in `main.tex`. |
| `figures/solution_overview.png` | High-level solution architecture diagram (Section III, Figure 1). |
| `figures/detailed_methodology.png` | Parallel ensembles, voting, consensus SHAP, and RAG evaluation diagram (Section IV, Figure 2). |
| `figures/process_flow_diagram.png` | Detailed workflow diagram (Section V, Figure 3). |

## Compilation (Overleaf / `pdflatex`)
1. Upload `main.tex`, `references.bib`, and the `figures/` folder to Overleaf (or compile locally with `pdflatex` + `bibtex`).
2. Ensure the three PNG figures remain in `figures/` matching the filenames referenced in `main.tex`.
