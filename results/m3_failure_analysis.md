# M3 — official M1 retrieval: actual A/B failure analysis

**Evidence source:** [real official M1 workflow run #24](https://github.com/Yangliz08/CS5481-teamproject/actions/runs/44859694803), on pinned M1 commit `e53dbbaf373c298ddc38a97f5251ad0727ac156e`. Detailed metrics and model/source fingerprints are in `results/m3_official_m1_summary.json`. The 30-day workflow artifact contains the unchanged A/B JSONL, M2 SQLite indexes and ranked results.

## What was actually tested

M1 delivered 506 A chunks and 225 B chunks across four fixed-revision Wikivoyage sources. M2 embedded all 731 chunks using the configured **real** FastEmbed MiniLM model and verified 21/21 index checks. M3 ran both cosine Top-5 and the frozen 55% semantic + 45% BM25 section-aware Top-5 using M2 Top-100 candidates. No fake chunks, synthetic backend, or fabricated scores were used in these experiments.

Two distinct labeled sets are **not** pooled: the original four M1 candidate questions used during M3's reranker configuration, and a new group of 20 M3-authored questions (five per source document), which use exact original-source evidence quotes to derive A/B chunk gold IDs before any retrieval. The 20 labels are source-backed developer diagnostics **not independently reviewed by M5** and are not the final blind evaluation.

| Set / Hit@5 | A cosine | A hybrid | B cosine | B hybrid |
| --- | ---: | ---: | ---: | ---: |
| M1 development questions (4) | 50% | **100%** | 25% | **100%** |
| M3 source-anchored diagnostics (20) | 80% | **95%** | 30% | **50%** |

On the 20 diagnostics, A's MRR@5 increased 0.592 → 0.792, while B's increased 0.202 → 0.475. Hybrid query latency increased to an average 34.24 ms for A and 56.01 ms for B (from 11.68 ms and 11.03 ms respectively for cosine-only).

## Evidence-based error decomposition

- **A Hybrid:** 19/20 source-anchor targets found within Top-5. The missing question is `M3_DIAG_01` (meaning of “Hong Kong”); its source Gold Chunk is within A's semantic Top-100, so the error is **reranking**, not first-stage candidate recall.
- **B Hybrid:** 10/20 targets found within Top-5. Candidate recall@100 is **16/20 (80%)**, so any method that only reranks the retrieved 100 chunks cannot exceed 80% Hit@5 on these exact gold labels, regardless of ranking quality.
- **B first-stage candidate misses:** `M3_DIAG_02` (electricity), `M3_DIAG_05` (English-language TV), `M3_DIAG_07` (Airport Express), and `M3_DIAG_10` (Shanghai Street). All have the source quote in the M1 B JSONL; the query embedding did not return the target among its Top-100.
- **B reranking misses despite candidate presence:** `M3_DIAG_04`, `M3_DIAG_08`, `M3_DIAG_12`, `M3_DIAG_13`, `M3_DIAG_14`, and `M3_DIAG_17`. These suggest the lexical/location combination may not generalize evenly across the longer 1600-character B chunks.
- **Per-document Hybrid Hit@5 (20 diagnostics):** A = DOC01 4/5, DOC02 5/5, DOC03 5/5, DOC04 5/5. B = DOC01 2/5, DOC02 2/5, DOC03 2/5, DOC04 4/5.

The four-question development set previously gave B Hybrid 100%; the diagnostic set's 50% is an important **generalization warning**, not a reason to manipulate the relevance labels or retune settings against the new diagnostic questions. The A/B question sets, M2 model and indexed M1 source are identical, but chunk sizes differ.

## What M5 should independently verify

1. Review the 20 source-anchored labels for alternate semantically relevant A/B chunks and possible multi-chunk answers. Exact string matches can undercount fully relevant chunks.
2. Check M1's original `M1_Q02` A gold labels: alternative `DOC02_A_0015` contains the same three waterfront sights but is not labelled Gold.
3. Evaluate the frozen retrieval settings on an M5-owned and human-reviewed set (target: 20 answerable + 5 unanswerable), ideally with questions authored without inspecting rankings.
4. Investigate B's Top-100 candidate misses and evaluate explicit lexical candidate union or different representation settings **only as a separately versioned method**, to preserve the current comparison.
5. Call M4's actual generation API only with an authorized key and have M5 audit claim-level citation support and abstention; the 48/48 current results validate M4's real **input contract**, not LLM answer correctness.

Nothing here is a claim of final rubric score or complete end-to-end LLM answer verification.
