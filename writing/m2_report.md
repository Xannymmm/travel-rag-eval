# M2 report section (draft) — Document Embedding and the Vector Knowledge Base

> Paste into `writing/m2_report.docx`, then compress with the group. Target 700–900
> words (≈1.2 pages of the 6-page limit). Every `{{...}}` is a real number from
> `artifacts/vector_db/manifest.json`; do not invent values.

## 4. Document Embedding and the Vector Knowledge Base

### 4.1 Requirements that shaped the design

The retrieval quality experiment in Section 5 compares two chunking strategies on
the same corpus. For that comparison to be meaningful, everything except the
chunking must be identical, so the storage layer has four obligations: (i) keep
the two strategies physically separate, (ii) rebuild deterministically from the
same source files, (iii) preserve enough provenance for a citation to be traced
back to the source document, and (iv) expose one retrieval call whose score
semantics are unambiguous. The chatbot interface is out of scope for this module.

### 4.2 Embedding model and preprocessing

We use `{{MODEL}}` ({{DIM}}-dimensional, multilingual) through
`{{PROVIDER}}`. The corpus mixes English and Chinese place names, so a
multilingual model avoids the sharp quality drop that an English-only encoder
shows on Chinese queries. Text is passed through a single preprocessing function
that applies the model-specific document prefix (`{{DOC_PREFIX|none}}`), and
question text goes through the matching query prefix (`{{QUERY_PREFIX|none}}`).
Vectors are L2-normalised at write time, so cosine similarity reduces to a dot
product and scores are bounded in [-1, 1]. The model identity, revision,
dimension, prefixes and normalisation flag are stored in `config.yaml`; the
loader rejects a dimension that disagrees with the model instead of silently
producing incomparable vectors.

Two consequences are worth stating explicitly. First, question vectors must be
produced by the same configured embedder as the document vectors; a mismatch
does not raise an error at query time, it simply returns wrong neighbours.
Second, chunks longer than the model's {{MAX_LEN}}-token context are truncated;
we record the token count and a `truncated` flag per chunk, and
{{N_TRUNCATED}} chunk(s) were affected, which we return to in Section 5.

### 4.3 Storage schema and A/B isolation

Each strategy is stored in its own SQLite file
(`artifacts/vector_db/kb_{{A|B}}.sqlite3`). This makes "an A query never
returns B chunks" a property of the storage layout rather than of a filter that
a later code change can drop. Each row keeps the chunk text, `doc_id`, `source`,
`location` and any extra source metadata next to the vector, so a retrieved hit
can be cited without re-reading the chunk files. Vectors are stored as
little-endian `float32` blobs. A small `meta` table per file records the model
id, dimension, metric, normalisation flag and a fingerprint of the
vector-affecting configuration; `manifest.json` aggregates the same information
for both strategies, including source-file SHA-1, row counts and every excluded
chunk with its reason.

We chose exact (brute-force) search over an approximate index. At this corpus
size ({{N_CHUNKS}} chunks) exact search is sub-millisecond and removes ANN recall
as a confounder between A and B; the whole search path is a matrix–vector product
and an `argsort`, which also makes the behaviour easy to audit.

### 4.4 Ingestion pipeline

Ingestion is a single idempotent command. It first validates each JSONL record
against the agreed schema, rejecting empty or duplicated `chunk_id`s,
strategy/file mismatches, empty `doc_id`s and chunks below the minimum length,
and logging a reason for every rejection. Valid chunks are embedded in batches
with exponential-backoff retries; a failing batch falls back to per-item retries
so one pathological chunk cannot fail the build. Identical text is embedded once:
a content-addressed cache keyed on `SHA-1(model id + preprocessed text)` is shared
by both strategies, so rebuilding is cheap and A/B differ only by chunk
boundaries. Embeddings are then written with a single `DELETE` + bulk `INSERT`
inside one transaction, and `chunk_id` is the primary key with an upsert clause,
so re-running the build cannot inflate the row count. The build reported
{{N_SOURCE_RECORDS}} source records, {{N_CHUNKS}} indexed chunks,
{{N_REJECTED}} rejections and {{N_FAILED}} embedding failures; the full list is in
`manifest.json`.

### 4.5 Query interface

M3 receives an ordered list of hits containing `rank`, `chunk_id`, `doc_id`,
`strategy_id`, `text`, `source`, `location`, `score`, `score_type`, `metric`,
`n_chars` and `n_tokens`. The contract is: `score_type=similarity` means larger
is closer, results are already sorted descending, the requested `strategy_id` is
echoed on every hit, and an unknown strategy or a wrong-dimension query raises an
explicit error rather than falling back to another collection or an empty result.
An empty index returns an empty list, which M3 keeps distinct from a failed call.

### 4.6 Verification

We verify the hand-off with seven automated checks plus a fresh-process reload:
row counts match the manifest and the source files, no row carries the other
strategy's id, the two `chunk_id` sets are disjoint, sampled rows hash-match M1's
text, each sampled chunk's own vector ranks itself first, and the score contract
is declared. {{VERIFY_RESULT}}. The test suite (19 offline tests) additionally
covers idempotent rebuild, dimension and strategy errors, and reloading the store
in a separate Python process, which is the failure mode that a single-process
test would miss.

### 4.7 Discussion

The main risk in this module is not model quality but silent inconsistency:
a stale index, a dimension mismatch or a dropped prefix all produce plausible
scores over meaningless neighbours. We therefore treat the config fingerprint,
the per-row dimension and the verification command as first-class artefacts.
Two limitations remain. Truncation affects long chunks, which interacts with the
A/B comparison, and scores are only comparable within one collection — the
absolute value of a cosine score is not interpretable across models. We report
relative rankings rather than absolute score thresholds for this reason.
