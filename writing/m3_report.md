# M3 — Query Embedding, Semantic Retrieval and Integration

**CS5481 Team Project | Contribution report section | 22 November 2026**  
**Scope:** M3 implementation and measured retrieval. This is a member contribution section, not a claim that the whole group's submission is complete.

## 1. Objective and interfaces

M3 transforms a user question into a traceable ranked list of evidence chunks and provides the command-line handoff to M4 generation. M1 owns the raw-source cleaning, provenance and chunking; M2 owns the document/query embedding model and isolated A/B vector stores; M4 owns generation and citation validation; M5 owns the evaluation rubric, human labels and aggregate results.

The shared `main.py` entry point also loads the agreed M4 generation settings (`provider`, `max_tokens`, `temperature`, `retry_limit`) and passes them to M4 only after explicit live-call approval. The M4 adapter now returns sanitized API error categories instead of raw transport exceptions.

The public M3 interface is:

```python
retrieve(question, stream="A", top_k=5, *, backend, config) -> list[dict]
to_generation_chunks(results) -> list[{"doc_id", "chunk_id", "text"}]
```

M3 uses M2's real `src.m2_adapter:create_backend` factory and the same FastEmbed multilingual model used to index the documents: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions, normalized cosine similarity). The existing index manifest is checked for configuration compatibility. The requested `stream` selects only one of M2's A/B SQLite stores. Each result retains stable source IDs, full text, raw vector score, source URL, location metadata and rank. The M4 projection contains exactly the three required fields; scores and locations remain in the audit record.

Successful searches with no evidence return an empty list, whereas embedding, malformed-index and vector-store failures raise an explicit error. The M3-owned `main.py` makes this distinction visible at the CLI boundary and does not import or call M4 for a retrieval-only run. Live generation requires an explicit call bound; no paid API request is made by default.

## 2. Reproducible corpus and retrieval method

The official M1 commit `e53dbbaf373c298ddc38a97f5251ad0727ac156e` provides four fixed-revision English Wikivoyage documents: Hong Kong, Kowloon, New Territories and Lantau Island. Strategy A has 506 chunks (800-character target, 100-character overlap) and Strategy B has 225 chunks (1,600-character target, 100-character overlap). M3 does **not** re-clean, regenerate or rename these M1 chunks. Its official experiment verifies raw-source SHA-256 values, original offsets, source URLs, stable IDs and A/B separation; then calls M2's real build and verify functions. All 731 chunks were indexed successfully, with zero rejected entries and 21/21 index checks passed.

For each question M3 first obtains the Top-100 candidates from M2 by cosine similarity. A configurable **Hybrid BM25 reranker** then combines normalized semantic score (weight 0.55) with lexical BM25 evidence (weight 0.45); the lexical component uses chunk content plus section/location metadata (weight 8.0). The system returns at most the configured Top-5 chunks, records scores and latency, and projects evidence to M4 without inventing source identifiers. The location weight was selected with reference to the four original M1 development questions, so the development set must not be treated as an unbiased final evaluation.

## 3. Results and interpretation

All figures in this section originate from real FastEmbed/SQLite experiments or M5's committed live run, not HashEmbedder/fake-backend test data.

| Retrieval set and method | A Hit@5 | B Hit@5 |
|---|---:|---:|
| Original M1 candidate questions (4), cosine Top-5 | 50.0% | 25.0% |
| Original M1 candidate questions (4), Hybrid Top-5 | 100.0% | 100.0% |
| Additional source-anchored questions (20), cosine Top-5 | 80.0% | 30.0% |
| Additional source-anchored questions (20), Hybrid Top-5 | **95.0%** | **50.0%** |

The 20-question diagnostic set contains five questions from each official source. Every answer is paired with a quoted source span whose presence in M1's cleaned text and unchanged A/B chunks is verified before retrieval. The set was not used to choose the current reranker parameters. However, the questions were authored by the M3 developer and the source-anchor labels are not independent M5 human judgments; the measured rates are diagnostic, not a blind test.

On these 20 questions, A Hybrid achieved Hit@1=70%, Hit@3=85%, MRR@5≈0.792 and average retrieval latency 34.24 ms. B Hybrid achieved Hit@1=45%, Hit@3=50%, MRR@5≈0.475 and average latency 56.01 ms. The initial Top-100 candidate pool included M1-mapped gold evidence for all A questions, but for only 16/20 B questions. Thus at least four B failures cannot be solved by reranking the same candidates. Another six B questions had gold chunks in the candidate pool but not in the final Top-5. **Longer chunks and the section-weighted reranker do not have uniform benefits.**

M5 subsequently contributed PR #5 with a 29-question evaluation set and a recorded **live LLM** batch (24 answerable, five labelled unanswerable). Its committed `results/summary.csv` reports the following for the current Hybrid method:

| M5 recorded measure | Strategy A | Strategy B |
|---|---:|---:|
| Retrieval Hit@5, 24 answerable | 23/24 = **95.83%** | 15/24 = **62.50%** |
| Answer accuracy, manually labelled | 22/24 = **91.67%** | 16/24 = **66.67%** |
| Hit@5 excluding M1's 4 tuning questions | 19/20 = **95%** | 11/20 = **55%** |
| Refusal on five unanswerable-labelled cases | 3/5 | 4/5 |

M5's ablation shows that removing location metadata weight (8.0 → 0.0) changes A Hit@5 from 23/24 to 22/24 but B from 15/24 to 17/24. **Do not claim one location weight is universally optimal.** M5's citation validity result (29/29 for each stream) checks that IDs are in retrieved evidence; it does not prove that every generated claim is supported by those sources. The evaluation also uses the 20 M3-authored questions, manual accuracy labels were assigned by one scorer with Claude-assisted initial review, and two time-sensitive “unanswerable” question labels (M5_U02/U03) require further source/label review.

## 4. Quality controls, failures and handoff

- Tests cover input validation, stream isolation, query-prefix consistency, score direction, Top-K upper bound, whitespace normalization, duplicate handling, provenance, backend errors, M4 projection and the main entry point's no-network default.
- Real M1 workflows save the exact A/B chunk files, model configuration, source hashes, SQLite vectors, ranked lists, raw scores, per-query latency, M4 handoff payloads and M2's verification report.
- M3's original source-backed real run submitted **48/48 valid input payloads** to M4's actual validator: eight M1 development-pair payloads plus 40 supplemental-pair payloads. That is an **input contract** check, separate from M5's later recorded live generation run.
- The failure analysis identifies B's candidate-recall ceiling, reranking errors, M1_Q02 alternate relevant evidence and the A/B location-weight tradeoff. Reported limitations are intentional; failed cases must not be hidden by relabelling gold chunks.
- `main.py` now provides a real CLI retrieval-only path without importing M4. Successful zero-hit retrieval is `insufficient_evidence`; backend exceptions are `retrieval_error`; live generation can happen only with an explicit maximum API-call approval. Synthetic completions, when explicitly requested for interface checks, are labelled `SYNTHETIC_NOT_FOR_REPORT`.

## 5. Deliverables and integration ownership

**M3-owned files:** `src/retrieval.py`, `main.py`, `tests/test_retrieval.py`, `tests/test_main_entry.py`, `tests/test_m2_integration.py`, `scripts/run_m3_official_m1.py`, `scripts/evaluate_m3_supplemental.py`, `docs/retrieval.md`, `examples/retrieval_sample.json`, `results/m3_official_m1_summary.json`, `results/m3_failure_analysis.md` and workflow configurations.

**Integration order:** M2 PR #3 and M1 PR #4 still need their owners' merge/review; M3 PR #2 is stacked on M2. M4 PR #1 owns `src/generate.py` and citation validation. M5 PR #5 contains the new integrated `main.py`/shared `config.yaml` snapshot; M3's safer owned version should be reconciled before merging PRs to `main`, rather than allowing competing copies to overwrite each other.

### Evidence references

1. M3 official real-data workflow and artifact: https://github.com/Yangliz08/CS5481-teamproject/actions/runs/44859694803
2. M3 code, test matrix and failure analysis: https://github.com/Yangliz08/CS5481-teamproject/pull/2
3. M5 live run, evaluation set, scoring limitations and A/B ablation: https://github.com/Yangliz08/CS5481-teamproject/pull/5
4. M1 source provenance: https://github.com/Yangliz08/CS5481-teamproject/pull/4
5. M2 model and SQLite contracts: https://github.com/Yangliz08/CS5481-teamproject/pull/3
