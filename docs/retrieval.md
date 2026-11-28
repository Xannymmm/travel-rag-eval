# M3: question embedding and semantic retrieval

Status: M3's real M1→M2 FastEmbed retrieval pipeline is integrated and has passed A/B SQLite and M4 input checks. M3 now owns the safe end-to-end `main.py` entry point and has reviewed M5 PR #5's live generation, 29-Q evaluation and location-weight ablation. Reporting materials are included under writing/, slides/ and speaking/. Updated 2026-11-22.

## 1. Responsibility

M3 receives a question, embeds it with the same embedding model used by M2 for document chunks, searches one selected vector index (A or B), and returns the highest-ranked text chunks with stable source IDs and scores.

M3 does not:
- clean or chunk source documents (M1);
- build document embeddings or persistent vector indexes (M2);
- generate the natural-language answer (M4);
- calculate final Hit@k or answer-accuracy results (M5).

M2 has now supplied `src.m2_adapter:create_backend`, which implements the two-method protocol below. The M3 branch is stacked on the M2 branch while M2's PR is awaiting merge. The M1 dataset is maintained on the separate `m1-data` branch (PR #4). The M3 official-corpus workflow checks out the reviewed M1 commit by SHA, so the run is not dependent on a moving branch head.

## 2. Public Python interface

```python
from src.retrieval import retrieve, to_generation_chunks

results = retrieve(
    question="Your question",
    stream="A",  # "A" or "B"
    backend=m2_backend,
)
retrieved_chunks = to_generation_chunks(results)
```

Each `retrieve()` result contains:
- `doc_id`: M1 source document ID
- `chunk_id`: M1 chunk ID, retaining its A/B prefix
- `text`: retrieved chunk text
- `score`: raw M2 score, interpreted according to `store_similarity`
- optional `source`, `location`, `strategy_id`, and `metadata`

`to_generation_chunks()` projects the result to M4's current required shape:
`{"doc_id": str, "chunk_id": str, "text": str}`.
M4 requires non-empty strings and rejects duplicate `(doc_id, chunk_id)` pairs. M1's committed `DOC01`–`DOC04` and `DOCxx_A/B_0000` IDs follow the ASCII letters/digits/underscore/period/hyphen convention and have been validated against M4's current validator. Chinese/Unicode IDs are currently rejected; if a future M1 corpus needs them, M3 and M4 validators must be changed together before integration.

## 3. M2 adapter integration

M3 depends on only two backend methods:

```python
class M2Backend:
    def embed_query(self, text: str) -> list[float]:
        """Use the same model/version/dimension as M2 document embeddings."""
        ...

    def search(self, query_vector, *, top_k: int, stream: str) -> list[dict]:
        """Search the A or B index and return normalized hits."""
        ...
```

Each hit returned by `search()` must be normalized to:

```python
{
    "doc_id": "DOC01",
    "chunk_id": "DOC01_A_0002",
    "text": "The original chunk text...",
    "score": 0.82,
    "source": "lecture1.pdf",  # optional
    "location": "p.3",         # optional
    "strategy_id": "A"         # optional
}
```

M2's adapter maps its actual vector-store result shape to this shape. Scores must be finite numbers. `store_similarity: true` means larger scores rank higher; `false` means smaller distances rank higher. M3 sorts explicitly and applies the threshold in the corresponding direction. The configured or explicit `top_k` is an upper bound: after threshold filtering and de-duplication, the result may contain fewer than `top_k` chunks (including zero). It is not a guarantee that exactly N results will be returned.

The implemented factory is `src.m2_adapter:create_backend`. M3 loads it with `--backend src.m2_adapter:create_backend`. The integration follows the M2 hand-off contract:

- M3 prepends `embedding.query_prefix`; M2 calls `encode_query(..., add_prefix=False)`, so the prefix is applied exactly once.
- The `stream` argument selects the A or B strategy index; unknown streams fail rather than falling back.
- M2 returns a finite `score` and `score_type`; M3 checks that `score_type` agrees with `vector_store.store_similarity` before ranking.
- M2's `meta` field is retained by M3 as `metadata`; provenance fields such as `source`, `location`, `strategy_id`, `metric`, `n_chars`, and `n_tokens` are also retained when present.
- M3 validates that a hit's `strategy_id`, when supplied, matches the requested stream.
- M2 configures `vector_store.max_top_k` (currently 100); M3 rejects a larger request before embedding the question.
- The M2 adapter distinguishes an empty result from an unavailable/corrupt index; M3 preserves that distinction.

## 4. Configuration

M3 reads only existing keys from shared `config.yaml`:

```yaml
embedding:
  query_prefix: ""
vector_store:
  store_similarity: true
  max_top_k: 100
retrieval:
  top_k: 5
  score_threshold: null
```

The current M2-owned settings in the shared config are FastEmbed with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensions, cosine similarity and `store_similarity: true`. Install the selected backend with `python -m pip install -r requirements.txt`; FastEmbed is pinned to `0.7.4`, the version used in the real M1/M2/M3 run. The query prefix is currently empty. Do not change vector-affecting settings after building the index unless both A and B are rebuilt.

Defaults are top_k=5, M2 candidate_k=100, hybrid BM25 reranking with semantic_weight=0.55 and location_weight=8.0, no threshold, similarity-descending vector candidate ordering and no query prefix. BM25 scores chunk text separately from M1's section/location metadata, then combines them as text BM25 + 8 × location BM25 before normalization. Set rerank_method=none to retain vector-only ordering. The core retrieval module and unit tests use only the Python standard library. The integrated M2 backend additionally requires the shared `requirements.txt` dependencies and one selected embedding provider; the current config selects FastEmbed 0.7.4, installed with `python -m pip install -r requirements.txt`.

## 5. Empty results versus failures

This distinction is essential for M4:

- A successful vector-store query returning `[]` means no qualifying evidence was found. It can be passed to M4 as an empty `retrieved_chunks` list, which M4 treats as `insufficient_evidence` without an API call.
- Embedding errors, vector-store/network errors, missing backend configuration and malformed backend responses raise a `RetrievalError` subclass. They must be handled as pipeline errors and must **not** be converted to `[]`, or a service outage would be falsely reported as lack of knowledge.

## 6. Run and test

Run from the repository root. The M3 unit and M2↔M3 integration tests use only NumPy, PyYAML and the deterministic HashEmbedder; they do not download a model or call a network service.

```bash
python -m pip install numpy PyYAML
python -m unittest discover -s tests -p "test_retrieval.py" -v
python -m unittest discover -s tests -p "test_m2_integration.py" -v
python tests/test_pipeline.py
```

The M3 unit tests use a fake backend and synthetic scores. The integration tests build temporary A/B SQLite indexes with M2's real `M2Backend` and HashEmbedder, then call M3 `retrieve()` and verify routing, score semantics, one-time query prefixing, metadata preservation and M4 projection. These are interface/integration checks only: HashEmbedder is lexical, not semantic, and the fixtures are not project-corpus evidence. GitHub Actions runs the M2, M3 and integration suites on Python 3.10, 3.11 and 3.12.

The production CLI has no synthetic `--sample` backend. It requires the configured M2 factory and a real built index. Fake backends and HashEmbedder remain confined to offline unit/integration tests; they are never used as experiment evidence.

The official workflow runs the exact M1 files, validates all source offsets and QA mappings, builds the isolated A/B indexes, and saves the results. For a local full run, check out the M1 branch into a separate directory and invoke the same runner:

```bash
git worktree add ../m1-data e53dbbaf373c298ddc38a97f5251ad0727ac156e
python -m pip install -r requirements.txt
python -m pip install -r requirements.txt  # fastembed==0.7.4 is pinned
python scripts/run_m3_official_m1.py \
  --m1-root ../m1-data \
  --m1-commit e53dbbaf373c298ddc38a97f5251ad0727ac156e \
  --output-dir run-output/m3-official-m1-v1 \
  --top-k 5
```

The runner writes `resolved_config.yaml` with absolute paths to the isolated M1 chunks and SQLite indexes. Use that exact config for additional CLI queries:

```bash
python -m src.retrieval \
  --config run-output/m3-official-m1-v1/resolved_config.yaml \
  --backend src.m2_adapter:create_backend \
  --stream A \
  --query "Where does the Peak Tram start?"
python -m src.retrieval \
  --config run-output/m3-official-m1-v1/resolved_config.yaml \
  --backend src.m2_adapter:create_backend \
  --stream B \
  --query "Where does the Peak Tram start?"
```

Each CLI result records latency, corpus version, embedding/vector-store/retrieval settings, the M2 index-manifest fingerprint and source-file hashes, raw semantic scores, M2 provenance metadata and the M4 projection. The official M1 runner additionally records candidate recall, vector-only baseline vs hybrid Hit@k, multi-chunk gold coverage and per-question latency. The production CLI has no synthetic `--sample` backend.

### M3-owned end-to-end entry: `main.py`

The main entry now belongs to the M3 branch rather than being supplied only as an integration patch in M5. On a locally built official M1 index, the default is real **retrieval-only**, without importing M4 and without sending any LLM request:

```bash
python main.py \
  --config run-output/m3-official-m1-v1/resolved_config.yaml \
  --stream A \
  --query "Which five geographical areas are identified as the main districts or island groups of Hong Kong?"
```

The entry point loads `generation.provider`, `generation.max_tokens`, `generation.temperature` and `generation.retry_limit` from the shared YAML configuration. M4 classifies HTTP status, TLS, timeout, network, invalid JSON/response and incomplete-completion failures using sanitized `error_code` values; M3 preserves that code without exposing raw response bodies.

For a successful nonempty retrieval, `status=approval_required`, `retrieval_status=ok`, `generation=None` and `retrieved` contains real hits. An actual no-hit returns `insufficient_evidence` (zero LLM calls); a failed index/embedding returns `retrieval_error` (not a false refusal). Optional M4 live generation is enabled only when `--approved-max-llm-calls N` is explicitly supplied and equals `generation.retry_limit + 1`, and M4's source has been merged. The `--mock-generation` mode is **synthetic for interface testing only** and may not be reported as real generation evidence.

`tests/test_main_entry.py` checks lazy M4 loading, A/B selection, genuine empty results, backend errors, cleanup, explicit call-budget approval, M4 error-code propagation, config limits, absent-M4 behavior and synthetic output labels. The official FastEmbed Actions workflow smoke-tests retrieval on both real M1 A/B indexes and runs the actual M4 `answer()` implementation against real retrieved chunks using an explicitly synthetic callback (zero paid API calls). M4's API error-classification suite is also run in the Python 3.10–3.12 matrix.

## 7. Official M1 corpus: real M2 indexing and M3 retrieval

The earlier one-article Wikivoyage pilot has been superseded and removed from the active M3 branch. The current experiment uses M1's exact committed data files, without re-cleaning or re-chunking them.

**Pinned M1 source:** [`m1-data` commit e53dbbaf](https://github.com/Yangliz08/CS5481-teamproject/commit/e53dbbaf373c298ddc38a97f5251ad0727ac156e) (M1 PR #4). The runner copies the M1 `data/` tree byte-for-byte into its isolated artifact and records SHA-256 hashes.

| M1 document | Source revision | Cleaned characters |
|---|---:|---:|
| DOC01 — Hong Kong | 5431932 | 205,412 |
| DOC02 — Kowloon | 5435962 | 55,830 |
| DOC03 — New Territories | 5435967 | 33,717 |
| DOC04 — Lantau Island | 5351791 | 25,284 |

All four source documents are Wikivoyage, licensed CC BY-SA 4.0. Their original HTML, metadata, cleaned text, cleaning statistics, manifest, and A/B chunk files are preserved in the experiment artifact.

### M1 data validation

The workflow runs M1's own `src/validate_chunks.py` and M3's independent fail-closed validation. The latter additionally verifies raw HTML SHA-256 against the manifest and metadata, cleaned character counts, exact chunk-to-cleaned-source offsets, source URLs, IDs, strategy fields, A/B disjointness, and every M1 QA-to-chunk mapping.

| Validation | Strategy A | Strategy B |
|---|---:|---:|
| Exact M1 chunks | 506 | 225 |
| Documents covered | 4 | 4 |
| Average chunk length | 727.40 | 1,517.16 |
| Minimum / maximum | 412 / 799 | 207 / 1,598 |
| Source-offset mismatches | 0 | 0 |
| Structural errors | 0 | 0 |

All 731 chunk IDs remain unchanged. A/B IDs are disjoint. All four M1 candidate questions have valid gold IDs in their corresponding source documents.

### Actual M2 build and verification

The run uses M2's configured `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` FastEmbed model (384 dimensions), normalized vectors, SQLite, and cosine similarity. It builds separate A/B databases from the copied M1 JSONL with `build(strict=True)`; the build rejected zero chunks and recorded zero embedding failures.

**M2 verification: 21/21 passed.**

- A index: 506/506 chunks, four source documents
- B index: 225/225 chunks, four source documents
- Correct embedding dimension and model ID in both indexes
- No cross-strategy rows
- Sampled text hashes and source matches passed
- Self-retrieval returned the original chunk at rank 1
- Zero shared A/B chunk IDs

### M3 retrieval experiment

Each of M1's four candidate QA questions was run against both streams. M3 compares the original M2 cosine top-5 with a hybrid ranking that retrieves the top 100 M2 candidates and combines 55% normalized semantic score with 45% normalized BM25. BM25 is computed separately over chunk text and M1's section/location field; the lexical score is `text_BM25 + 8 × location_BM25`. This section-aware boost helps when a chunk starts mid-section and the heading is carried only in M1 metadata.

| Metric | A vector-only | A hybrid | B vector-only | B hybrid |
|---|---:|---:|---:|---:|
| Candidate recall@100 | — | 100% | — | 100% |
| Hit@1 | 25% | 50% | 0% | **100%** |
| Hit@3 | 50% | 75% | 25% | **100%** |
| Hit@5 | 50% | **100%** | 25% | **100%** |
| Gold-chunk recall@5 | 37.5% | **87.5%** | 25% | **100%** |
| Questions with all gold chunks@5 | 25% | **75%** | 25% | **100%** |
| MRR@5 | 0.375 | 0.675 | 0.125 | **1.000** |
| Mean retrieval latency | 15.56 ms | 46.52 ms | 14.67 ms | 75.02 ms |

The candidate pool contains all M1-labelled gold IDs for all eight question/stream pairs. Hybrid ranking improves Hit@5 from 50% to 100% for A and 25% to 100% for B on this four-question candidate set. It improves gold-chunk recall@5 from 37.5% to 87.5% for A and 25% to 100% for B. All M1-mapped gold chunks are present in the B top-5 for all four questions; A retrieves all mapped gold chunks for three of four questions. The latency increase is expected from reranking 100 candidates and computing BM25; the actual measurements are recorded per query in the artifact. The section-location weight was calibrated on these same four M1 candidates, so it is a provisional setting and must be validated on M5's held-out questions before making general accuracy claims.

**Multi-chunk relevance caveat:** Hit@k counts a question as a hit when at least one M1 gold chunk is retrieved. M1_Q02 has two gold chunks in Strategy A; the current top-5 contains one of those two (50% explicit gold coverage). The fifth result is `DOC02_A_0013`; another retrieved chunk, `DOC02_A_0015`, also contains the three named sights in its list. M5 should review whether M1's A-side gold mapping should include that alternative evidence chunk. The M1 labels were not silently changed by M3. The runner records `gold_recall@k` and `all_gold@k` in addition to standard Hit@k so multi-chunk evidence completeness remains visible.

### Additional 20 source-anchored questions: generalization diagnostic

M3 adds `examples/m3_supplemental_source_qa_v1.jsonl` with **20 new answerable questions (five per M1 document)**. They are not the four tuning questions. The questions were authored from original M1 evidence; each record carries `doc_id`, an answer and a literal source quote. The validation in `scripts/evaluate_m3_supplemental.py` verifies the quote against the original M1 cleaned text and locates it in M1's **unchanged** A and B chunks *before* running retrieval. It rejects missing labels, short evidence anchors, duplicate QIDs and mismatched sources. Its tests are part of the Python CI matrix.

This is a real corpus experiment but a **developer-authored diagnostic**, not blind, independently reviewed M5 Gold. The M3 reranker weights remain frozen at `semantic_weight=0.55` and `location_weight=8.0` throughout this extra evaluation and are **not changed** to fit these 20 questions.

[Successful official M1 workflow #24](https://github.com/Yangliz08/CS5481-teamproject/actions/runs/44859694803) includes both the original four-question run and these 20 diagnostics, 40 extra real A/B retrieval calls, full ranked hits, raw scores, timings, exact-source labels and the supplemental M4 handoff.

| 20-question diagnostic | A cosine | A Hybrid | B cosine | B Hybrid |
| --- | ---: | ---: | ---: | ---: |
| Hit@1 | 45% | **70%** | 15% | **45%** |
| Hit@3 | 70% | **85%** | 25% | **50%** |
| Hit@5 | 80% | **95%** | 30% | **50%** |
| MRR@5 | 0.592 | **0.792** | 0.202 | **0.475** |
| Top-100 candidate recall | — | 100% | — | **80%** |
| Mean latency | 11.68 ms | 34.24 ms | 11.03 ms | 56.01 ms |

The difference from the four M1 development questions (where both Hybrid streams showed 100% Hit@5) is material. On the additional diagnostics, **A Hybrid 19/20** but **B Hybrid only 10/20** explicit source anchors are reached in Top-5. B's candidate recall@100 is only 16/20, so simply reranking the same 100 dense candidates cannot reach better than 80% Hit@5 against these exact labels. Six further B misses have gold chunks in the candidate pool but ranked outside Top-5.

The results are preserved in `results/m3_official_m1_summary.json` and the full error breakdown is in `results/m3_failure_analysis.md`. The literal source-quote mapping can omit semantically adequate alternative chunks; M5 must review labels independently. **Do not replace the M5 blind evaluation with either of these development/diagnostic sets.**

### Actual M4 input validation

The workflow checks out M4's current production `src/generate.py` and passes eight M1-development and 40 additional source-anchored M3 payloads through M4's real `answer()` input validator.

**M4 input contract: 48/48 accepted (8 original M1 + 40 supplemental).**

All 48 reach `configuration_error` only because the workflow deliberately loads no LLM credentials; none is rejected as `invalid_input`. The validation makes zero paid API calls. This proves the actual M3-to-M4 data contract, not live DeepSeek answer generation.

### Reproducible run and artifact

[GitHub Actions official M1 run #24](https://github.com/Yangliz08/CS5481-teamproject/actions/runs/44859694803) builds the pinned M1 corpus, verifies M2, runs M3, validates M4's input gate, and uploads `m3-official-m1-v1` for 30 days. The artifact contains the complete M1 data snapshot, exact A/B JSONL, SQLite indexes, resolved config, captured A/B production-CLI smoke outputs (five hits each), M1/M2 validation reports, ranked retrieval results, candidate-pool diagnostics, the supplemental 20-Q source mapping, supplemental A/B results and summary, both M4 handoffs and contract reports, original summary metrics, and run manifest. Permanent compact metrics and failure explanations are also committed under `results/` (the complete SQLite/index artifact expires after 30 days).

## 8. M5 handoff: Hit@k input and calculation

M3 supplies the ranked retrieval list; M5 owns the official evaluation script and relevance judgments. For each evaluation question, M5 needs a frozen set of relevant chunk IDs, represented as `(doc_id, chunk_id)` pairs. The same gold set must be used for A and B.

For a question `q`, define:

```text
Hit@k(q) = 1, if any of the top-k retrieved (doc_id, chunk_id) pairs
              appears in q's relevant-pair set
           0, otherwise

Mean Hit@k = sum(Hit@k(q) for all evaluated questions) / number of questions
```

M5 should calculate this separately for streams A and B, using the same question set, gold relevance labels, corpus version and retrieval configuration. An empty retrieval list has Hit@k = 0 for that question. Keep the full ranked result list, raw scores, query latency and configuration with each question so the result can be audited. The four-question M1 candidate QA set is an integration validation set, not the final M5 evaluation set.

Suggested per-question relevance record (the final file name/schema belongs to M5):

```json
{
  "qid": "q01",
  "relevant_chunks": [
    {"doc_id": "DOC01", "chunk_id": "DOC01_A_0002"}
  ]
}
```

The example above is a schema suggestion only; relevance labels must come from the team's reviewed answer key, not from M3's retrieved results.

### M5 team update — 29-question real generation run (PR #5)

M5 [PR #5](https://github.com/Yangliz08/CS5481-teamproject/pull/5) has now submitted `data/eval/qa.jsonl` with 24 answerable questions (the original four M1 development cases plus 20 M3-authored source-anchored cases) and five labelled unanswerable questions. It also reports live M4 generation and manual answer correctness in `results/summary.csv`. This was done by M5, not by the M3 input-validation workflow.

| M5 reported metric | Strategy A | Strategy B |
|---|---:|---:|
| Hit@5 on 24 answerable cases | 23/24 = 95.83% | 15/24 = 62.50% |
| Manually scored answer accuracy | 22/24 = 91.67% | 16/24 = 66.67% |
| Hit@5 excluding 4 M1 development questions | 19/20 = 95.00% | 11/20 = 55.00% |
| Refusal on 5 no-answer labelled cases | 3/5 | 4/5 |

In M5's **retrieval-only location-weight ablation**, setting `location_weight=0` changed A Hit@5 from 23/24 to 22/24 but B Hit@5 from 15/24 to 17/24. **Do not silently retune the frozen `location_weight=8.0` against these same evaluation questions**; the observed trade-off needs separate, independently labelled confirmation. M5 citation validity means retrieved ID membership, not semantic claim-level support. M5 discloses that one scorer accepted Claude-assisted initial labels, and that the 20-question M3-authored set is not independently blind. The labels of M5_U02 and M5_U03 require review because the corpus includes related historical Disneyland/Octopus prices but the questions ask for **current 2026** facts.

M3 has reviewed M5's temporary `main.py` and now supplies an M3-owned version that permits real retrieval without requiring M4 to be present, and fails closed on backend errors. M5 and the group should reconcile the two versions when merging PRs, preserving M5's confirmed *four English Wikivoyage documents* corpus-scope correction in its `config.yaml`.

## 9. Current limitations and next integration steps

1. M1's data is available on the pinned `m1-data` commit and is used in the official M3 workflow. M1 PR #4 is still separate from `main`; keep the pinned commit recorded until that PR is merged.
2. M5 PR #5 now provides 29 questions and a recorded live generation evaluation. The set consists of M1's original four development questions, M3's 20 source-anchored questions, and five unanswerable-labelled cases; it is not independently blind. M5 should arrange independent review of relevance, answer correctness and citation support before final submission.
3. M1_Q02's Strategy A mapping has two gold chunks; only one mapped gold ID appears in the current top-5. A retrieved alternative chunk appears to contain the complete sight list, so M5/M1 should review the relevance mapping before final evaluation.
4. The current section-location weight (8.0) was calibrated on the same four M1 candidate questions; the 20-question additional diagnostics show a large performance drop on B (Hybrid Hit@5 50%, Top-100 candidate recall 80%). This is a real known failure, not a reason to relabel source evidence. M5 must validate any new candidate-discovery/ranking changes on a separate independently reviewed question set. The Python runtime is now pinned to FastEmbed 0.7.4, and the official workflow asserts that exact version. The M2 FastEmbed adapter does not currently pass an immutable model revision to `TextEmbedding`; the package's model registry therefore determines the model files. For stronger rebuild provenance, M2 should record the downloaded model-file hashes (or expose an immutable model revision) before the final frozen run. The current SQLite indexes and run artifact preserve the exact vectors used in this measured run.
5. M3's actual input-validator workflow passed 48/48 real payloads with zero LLM calls; separately, M5 PR #5 has recorded a live LLM evaluation. These two checks must remain clearly distinguished. M5's citation-ID validation does not prove citation support for each generated claim.
6. M5's ablation shows the section/location weight improves A but harms B on the current QA set (A 23/24 vs 22/24; B 15/24 vs 17/24). The M3-authored 20 questions may omit equivalent alternative chunks. M5_U02/U03 ask for *current 2026* prices while the corpus contains undated historical amounts; those amounts do not establish a current price, but the temporal wording and refusal scoring should remain explicit in the final report. Do not represent the current scores as a blind gold-standard evaluation.

The next M3/M5 handoff is the full ranked A/B results, candidate-pool recall, gold coverage, per-query latency, model/index fingerprint and frozen retrieval settings in the run artifact. M5 owns the reviewed relevance labels and final corpus-wide evaluation.
