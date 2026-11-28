# M3 contribution slides — two-slide presentation source

## Slide 1 — M3: Real Semantic Retrieval (M1 → M2 → M3 → M4)

**Goal:** Convert a user question into a ranked, source-traceable Top-5 evidence set.

**Implementation**
- Exact M1 corpus: four Wikivoyage articles, Strategy A **506 × 800-char** chunks and Strategy B **225 × 1,600-char** chunks (100-char overlap).
- M2's actual **FastEmbed multilingual MiniLM, 384-dim → cosine/SQLite**. M3 embeds the question using the *same* model; selects only the requested A/B store.
- M3 retrieves Top-100 M2 candidates; section-aware Hybrid rerank = **0.55 semantic + 0.45 BM25**. Top-5 output retains `doc_id`, `chunk_id`, source, location and scores.
- M4 receives exactly `[{doc_id, chunk_id, text}]`. Errors are distinct from successful zero-hit results.
- M3-owned `main.py` supports **real retrieval without loading M4**; the official workflow also tests the actual M4 `answer()` function with real retrieved chunks and a synthetic callback, without paid API calls.
- Shared generation settings (provider, max tokens, temperature, retry limit) are passed from `config.yaml`; API errors return safe categories such as `http_429` and `timeout`.
- `fastembed==0.7.4` is pinned to the real experiment runtime.

**Verified:** 731/731 real M1 chunks indexed; 21/21 M2 index checks passed. 48/48 earlier real M3→M4 payload validations passed.

**Visual suggestion:** horizontal flow of four modules; show A and B indexes under M2 with separate arrows to M3.

---

## Slide 2 — A/B Results, Failure Analysis & Takeaway

| Hit@5 | A cosine | A Hybrid | B cosine | B Hybrid |
|---|---:|---:|---:|---:|
| 4 M1 tuning questions | 50% | 100% | 25% | 100% |
| 20 additional source-anchored questions | 80% | **95%** | 30% | **50%** |
| M5 24 answerable questions (Hybrid only) | — | **95.83%** | — | **62.50%** |

**Why results differ**
- B Top-100 candidate recall on 20 extra questions = **80%**: four gold targets never reach reranking.
- M5 ablation: removing location weight changes Hit@5 **A: 95.83% → 91.67%**; **B: 62.50% → 70.83%**. Benefits differ by chunk strategy.
- M5 live generation answer accuracy: **A 91.67%, B 66.67%** (single scorer).

**Takeaway:** Smaller A chunks plus Hybrid ranking retrieved more of this source-anchored evidence; B remains limited by first-stage recall. Labels were not independently blind-reviewed, so this is a measured comparison, **not a claim of perfect retrieval**.

**Visual suggestion:** bar chart of M5 Hybrid Hit@5 A vs B, plus one small “failure split” showing 4 B candidate misses and 6 ranking misses in the 20-Q diagnostic set.

**Evidence:** M3 PR #2 (real FastEmbed workflow) and M5 PR #5 (live evaluation and ablation).
