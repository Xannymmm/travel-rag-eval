# M2 hand-off: document embedding & vector store

Owner: M2. Readers: M3 (query side), M4/M5 (consumers of retrieved chunks), M1 (source data).

Status: **the pipeline is implemented and test-verified.** The real index is not built yet
because M1's `data/chunks/{A,B}.jsonl` do not exist on `main`. Every number below marked
`{{...}}` must be taken from `artifacts/vector_db/manifest.json` after the real build.

---

## 1. What is stored

Two physically separate SQLite files, one per chunking strategy, named by the shared
config (`vector_store.collection_A: kb_A`):

```
artifacts/vector_db/kb_A.sqlite3          # A = 800 chars / 100 overlap
artifacts/vector_db/kb_B.sqlite3          # B = 1600 chars / 100 overlap
artifacts/vector_db/manifest.json         # build record: model, dim, counts, hashes
artifacts/cache/embeddings.sqlite3        # content-hash embedding cache (A and B share it)
```

One row = one M1 chunk. The full text and its provenance are stored **next to** the
vector, so a search hit is citable without reading M1's JSONL again.

| Column | Meaning |
| --- | --- |
| `chunk_id` | Primary key, identical to M1's `chunk_id` |
| `doc_id` | Source document id from M1 |
| `strategy_id` | `A` or `B`; checked on every read |
| `text` | Chunk text exactly as M1 wrote it (the embedded text is `document_prefix + text`) |
| `source` | M1's source string (URL / filename) |
| `location` | M1's locator, e.g. `chars 800-1600`, `p.12`, `§3.2` |
| `text_sha1` | Hash of `text`, used by `verify` to detect silent corruption |
| `n_chars`, `n_tokens`, `truncated` | Size diagnostics; `n_tokens` is `null` on the `fastembed` backend (no tokenizer exposed) |
| `dim` | Vector length, repeated per row so mixed-dimension files are detectable |
| `vector` | little-endian `float32` blob, L2-normalised when `embedding.normalize: true` |
| `meta_json` | Any extra M1 fields (title, section, page), preserved verbatim |
| `created_at` | UTC timestamp of the row write |

`meta` table (per file): `schema_version`, `strategy_id`, `model_id` (e.g.
`fastembed:sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2@d384`),
`dim`, `metric`, `score_type`, `normalized`, `config_fingerprint`, `source_file`,
`source_sha1`, `n_source_records`, `n_rejected`, `n_failed`, `built_at`.

### Why SQLite instead of FAISS/Chroma

* Zero setup, one file per collection, trivially copyable.
* Exact (brute-force) search is faster than an approximate index at this corpus size,
  and exactness makes the A/B comparison fair — no ANN recall difference between streams.
* Physical file separation makes "A results never contain B chunks" a property of the
  storage layout, not of a `WHERE` clause someone can forget.
* The search path is ~30 lines of NumPy, so the report can explain it completely.

---

## 2. Configuration (shared `config.yaml`)

M2 owns these blocks. `src/config.py` maps the team's key names to the internal ones,
so nobody else needs to know both spellings:

| Team key | Internal | Meaning |
| --- | --- | --- |
| `embedding.provider` | same | `fastembed` / `sentence_transformers` / `openai` / `hash` |
| `embedding.model` | same | model id |
| `embedding.version` | `revision` | model revision / version tag |
| `embedding.dimension` | `dim` | must equal the model output size (checked at load) |
| `embedding.query_prefix` / `document_prefix` | same | model-specific prefixes (e5 needs them) |
| `embedding.normalize` | same | L2-normalise on write and on query |
| `vector_store.collection_A` / `_B` | same | file names: `kb_A.sqlite3`, `kb_B.sqlite3` |
| `vector_store.metric` | same | `cosine` / `l2` / `ip` (mapped to `dot`) |
| `vector_store.store_similarity` | `score_type` | `true` → larger is closer; `false` → distance |
| `retrieval.top_k` | `default_top_k` | default when the caller passes no `top_k` |

Current choice: `fastembed` + `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
(384-d, zh+en, ~220 MB ONNX, no PyTorch). Alternatives are listed in `config.yaml` comments.
Changing any vector-affecting value changes the config fingerprint; rebuild the index.

---

## 3. Commands

Run from the repository root.

```powershell
python -m pip install -r requirements.txt
python -m pip install fastembed            # one backend; see §2

# 0) environment + data + index readiness (prints OK / TODO per item)
python -m src.embed_index doctor

# 1) schema check on M1's files, no model, no DB writes
python -m src.embed_index validate

# 2) build both collections (idempotent: DELETE + INSERT in one transaction)
python -m src.embed_index build

# 3) acceptance checks
python -m src.embed_index verify

# 4) counts / model / score contract
python -m src.embed_index stats

# 5) M2 self-test: one question against one stream
python -m src.embed_index search -S A -q "Where does the Peak Tram start?" -k 5

# 6) raw A/B sample for M3 (M3 owns examples/retrieval_sample.json)
python -m src.make_examples
```

Offline rehearsal before M1's data exists (synthetic text, separate store root, never
touches the real index):

```powershell
python -m src.make_demo_chunks
python -m src.embed_index build  --demo --backend hash
python -m src.embed_index verify --demo --backend hash
python -m src.make_examples      --demo --backend hash
```

Exit codes: `0` ok, `1` a verification check failed, `2` configuration/usage error.

---

## 4. Interface to M3 (agreed contract)

M3 does not import M2 internals; it loads a factory named `module:function`:

```powershell
python -m src.retrieval ^
  --backend src.m2_adapter:create_backend ^
  --stream A ^
  --query "Where does the Peak Tram start?"
```

`src/m2_adapter.py` implements exactly the two methods in M3's
`docs/retrieval.md` §3:

```python
backend = create_backend(config)          # config = yaml.safe_load(config.yaml)
vector  = backend.embed_query(question)   # list[float]
hits    = backend.search(vector, top_k=5, stream="A")
```

Rules both sides rely on:

1. **The query prefix is applied once.** M3 prepends `embedding.query_prefix` before
   calling `embed_query`; the adapter therefore embeds the string as given
   (`encode_query(..., add_prefix=False)`). If both applied it, every query would be
   embedded as `"query: query: ..."` with no error at all.
2. **Same model, same dimension.** The adapter opens the index and raises
   `ConfigError` if the stored `model_id`/`dim` differ from the current config. A
   silent mismatch is the most expensive failure mode in RAG.
3. **`stream` is M2's `strategy_id`.** Only configured streams exist; an unknown
   stream raises, it never falls back.
4. **Score direction** comes from `vector_store.store_similarity`; M3 sorts
   explicitly. Current value `true` → cosine similarity, larger is closer, range
   `[-1, 1]`.
5. **Empty result vs failure.** `[]` = the index is empty / nothing qualified. A
   missing or broken index raises. M3 must not turn an exception into `[]`, or an
   outage would be reported as "no evidence".
6. **IDs.** M3/M4 accept `[A-Za-z0-9_.-]+` only. M2 does not rewrite M1's IDs;
   `validate` and `audit_chunk_ids()` warn when an ID would be rejected downstream.

Each hit:

```json
{
  "rank": 1,
  "chunk_id": "HK-CENTRAL-A-003",
  "doc_id": "HK-WIKIVOYAGE-CENTRAL",
  "strategy_id": "A",
  "text": "The Peak Tram ...",
  "source": "https://en.wikivoyage.org/wiki/Hong_Kong/Central",
  "location": "chars 2400-3168",
  "score": 0.613842,
  "score_type": "similarity",
  "metric": "cosine",
  "n_chars": 768,
  "n_tokens": 181,
  "meta": {"title": "Central", "section": "Get around"}
}
```

Downstream: M3's `to_generation_chunks()` projects this to
`{doc_id, chunk_id, text}` for M4. M4 rejects duplicate `(doc_id, chunk_id)` pairs;
M2's primary key guarantees chunk_ids are unique inside one collection.

---

## 5. A/B isolation

* Different files, different `strategy_id` column values, no shared table.
* M1 must give disjoint `chunk_id`s (`...-A-...` vs `...-B-...`). `verify` fails if the
  two sets intersect.
* The embedding cache is shared on purpose: identical text in A and B is embedded once.
  This does not merge the collections and does not affect scores.

## 6. Acceptance checks (`python -m src.embed_index verify`)

| Check | Meaning |
| --- | --- |
| `index_exists` | the stream's file exists |
| `manifest_entry` | `manifest.json` records the build |
| `count_matches_manifest` | rows == `n_chunks` |
| `dim_matches_embedder` / `model_matches_embedder` | index and current config agree |
| `no_cross_strategy_rows` | no row carries the other stream's id |
| `sample_text_hash` | sampled rows are not corrupted |
| `sample_matches_m1` | sampled text is byte-identical to M1's JSONL |
| `self_retrieval_rank1` | a chunk's own vector ranks itself first |
| `score_contract` | metric and sort direction are declared |
| `strategies_are_disjoint` | no shared `chunk_id` between A and B |

Restart behaviour is covered by `tests/test_pipeline.py::test_restart_reloads_same_index`,
which builds the store, then counts rows in a **new Python process**.
`test_m2_adapter_speaks_m3_protocol` checks the M3 contract, including "prefix applied once".

## 7. Ingestion counts and failures

`build` writes `n_source_records`, `n_chunks`, `n_rejected`, `n_failed`, `n_cached` and up
to 50 rejected/failed records into `manifest.json`, and logs every rejection to
`artifacts/logs/embed_YYYYMMDD.log`.

A chunk is rejected (excluded, with a reason) when: it misses a required field,
`chunk_id` is empty or duplicated with different text, `strategy_id` contradicts the file,
`doc_id` is empty, or `text` is shorter than `corpus.min_chunk_chars` (default 20). A chunk
counts as a failure when the backend errors on it after item-level retries.

Rule for the report: **rows in the store = valid chunks − embedding failures**, and every
excluded item is listed in the manifest. `--strict` turns any exclusion into a non-zero
exit, for the final frozen run.

## 8. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `ModuleNotFoundError: fastembed` / `sentence_transformers` | install a backend (§2) or use `--backend hash` for the smoke test |
| `embedding.model is still TODO` | the shared config has not been filled; M2 must set it before anyone builds |
| `embedding.dimension is still TODO` | same; set the model's output dimension |
| `embedding.dim=... does not match model output` | wrong `dimension` in `config.yaml`; the error prints the real value |
| `query vector dim ... != index dim ...` | M3 embedded the question with another model/prefix; use this adapter |
| `index 'A' was built with ... but the configured embedder is ...` | rebuild after changing the model; scores are meaningless otherwise |
| `no index file at ...` | run `build`, or you used `--demo` in one command and not another |
| `unknown strategy_id` / `stream must be one of` | only `A`/`B` exist |
| Build takes minutes and prints nothing | first run downloads the model; later runs hit `artifacts/cache/embeddings.sqlite3` |
| Scores all ≈0 and text looks random | `hash` backend; rebuild with a real model |
| `n_tokens` is `null` everywhere | `fastembed` has no tokenizer (see §1) |

## 9. 速查（中文）

* 存什么：一块切片 = 一条记录（文本 + 向量 + `doc_id/source/location`），A/B 两个独立 sqlite 文件（`kb_A.sqlite3`、`kb_B.sqlite3`）。
* 重建：`python -m src.embed_index build`，重复执行行数不变（先清空再写入，同一事务）。
* 给 M3 的工厂：`src.m2_adapter:create_backend`，两个方法 `embed_query(text)` 与 `search(vector, top_k=, stream=)`。
* 分数：`store_similarity: true`，越大越相似，范围 [-1,1]；M3 会再排序，M2 已排好。
* 前缀只加一次：M3 自己加 `query_prefix`，所以适配器不再加。
* 出问题先跑：`python -m src.embed_index verify`，每项 PASS/FAIL 都有原因。
