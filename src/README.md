# src/

| File | Owner | Purpose |
|---|---|---|
| `../prepare.py` | **M1** | Loading, cleaning and A/B chunking (repository root) |
| `embed_index.py` | **M2** | Document embedding and A/B index build/load/rebuild (`doctor`, `build`, `verify`, `stats`, `search`) |
| `vector_store.py` | **M2** | Vector store wrapper, one SQLite file per stream, `search()` |
| `m2_adapter.py` | **M2** | Factory `create_backend(config)` implementing M3's backend protocol |
| `config.py` | **M2** | Config loader: dotted keys, team-key mapping, fingerprint |
| `embeddings.py` | **M2** | Embedding backends (fastembed / sentence_transformers / openai / hash), prefixes, cache |
| `make_examples.py` | **M2** | Writes `examples/m2_index_sample.json` (raw A/B hits for M3) |
| `make_demo_chunks.py` | **M2** | Synthetic chunks for offline rehearsal; never project evidence |
| `retrieval.py` | **M3** | Question embedding, top-k retrieval |
| `generate.py` | **M4** | LLM call, checking citations, no-answer handling |
| `validate_eval_set.py` | **M5** | Validate QA schema and map gold evidence to A/B chunks |
| `evaluate.py` | **M5** | Batch retrieval/generation, per-question metrics, call-count gate |
| `evaluate_ablation.py` | **M5** | Retrieval-only location-weight ablation |
| `validate_summary.py` | **M5** | Recompute/check summary metrics from per-question CSV |

M1's `prepare.py` lives in the repository root. The end-to-end `main.py` also
lives in the root; it connects M3 retrieval to M4 generation and requires an
explicit approved-call bound before making live LLM requests.

M2 run commands are in `docs/vector_store.md`; the M3 factory is
`src.m2_adapter:create_backend`.
