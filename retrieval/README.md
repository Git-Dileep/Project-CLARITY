# `retrieval/` — Vector Knowledge Base, MITRE Mapping & Web Cache

## Purpose
Implements the Retrieval-Augmented Generation (RAG) knowledge subsystem: curating IoT cybersecurity references, indexing chunks in ChromaDB, mapping attack types to MITRE ATT&CK techniques, and caching Tavily web searches deterministically.

## Files & Functions
| File | Key Functions / Contents | Role |
| :--- | :--- | :--- |
| `kb_manifest.json` | 25 document entries (`KB-001`..`KB-025`) | Curated IoT threat intelligence corpus (OWASP IoT Top 10, ETSI EN 303 645, NIST SP 800-213/8259A, ENISA, CISA advisories, MITRE ATT&CK, RFCs, malware profiles). |
| `ingest.py` | `load_manifest()`, `chunk_document()`, `build_kb()`, `test_retrieval()` | Splits each manifest doc into 500-char chunks (50-char overlap) and upserts them into persistent ChromaDB (`retrieval/chroma_db/`, collection `clarity_kb`, cosine metric). |
| `retrieve.py` | `get_collection()`, `extract_query_from_alert()`, `retrieve_for_alert()` | Queries `clarity_kb` for top-$k$ chunks (`k=5`), computes `1.0 - distance` similarity scores, and logs queries to `logs/retrieval.log`. |
| `tools.py` | `map_mitre_attack()`, `get_cached_tavily_search()` | Maps 5 core attack types (`DDoS-SYN_Flood`, `DDoS-UDP_Flood`, `Mirai-BruteForce`, `Recon-PortScan`, `Vulnerability-Exploit`) to MITRE ATT&CK IDs (fallback `T1498`), and executes cached Tavily searches per `alert_id` under `cache/tavily/` (with mock fallback when `TAVILY_API_KEY` is unset). |

## Dependencies & Interactions
* Depends on `chromadb` and `tavily-python`.
* Verified by `tests/test_retrieval.py` and `tests/test_tools.py`.
* Designed to feed `retrieval_data` into `generation/llm_runner.py`.

## Execution
```bash
python retrieval/ingest.py
```
