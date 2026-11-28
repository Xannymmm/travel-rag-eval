# M2 slides (2 pages) — outline + copy

Target: 1–2 slides, ≈2.5 minutes. English. All numbers must come from
`artifacts/vector_db/manifest.json` after the real build. Replace `{{...}}`.

---

## Slide 1 — "From chunks to a queryable knowledge base"

**Title:** Embedding and storing the HK tourism knowledge base
**Subtitle:** M2 — one model, two isolated collections, one rebuildable command

**Left: pipeline diagram** (4 boxes, left to right)

```
M1 chunks A/B.jsonl
      │  validate (schema, ids, strategy, min length)
      ▼
  batch embed  ──▶  cache  sha1(model + prefix + text)
      │                    (A and B share it)
      ▼
  per-strategy SQLite          artifacts/vector_db/kb_A.sqlite3
  text + vector + provenance   artifacts/vector_db/kb_B.sqlite3
      │
      ▼
  manifest.json  model · dim · metric · counts · rejects · source sha1
```

**Right: one real row** (screenshot from `stats`, or paste JSON)

```json
{"chunk_id": "{{CHUNK_ID}}", "doc_id": "{{DOC_ID}}", "strategy_id": "A",
 "location": "{{LOCATION}}", "source": "{{SOURCE}}",
 "dim": {{DIM}}, "n_chars": {{N_CHARS}}, "n_tokens": {{N_TOKENS}}}
```

**Bottom strip — the four guarantees** (chips, one line each):

* A/B in separate files → no cross-strategy leakage by construction
* `DELETE` + `INSERT` in one transaction → rebuild never duplicates rows
* config fingerprint + per-row dim → a stale or mismatched index fails loudly
* `score_type=similarity` → larger is closer, already sorted for M3

---

## Slide 2 — "The contract, and the evidence"

**Title:** What M3 gets, and how we know it is correct

**Left: the call**

```python
with build_retriever(cfg) as r:
    hits = r.search("Where does the Peak Tram start?", "A", top_k=5)
# -> [{rank, chunk_id, doc_id, strategy_id, text,
#      source, location, score, score_type, ...}, ...]
```

Three bullets:
* question vector and document vectors come from **one** configured embedder
* unknown strategy / wrong dimension → explicit error, never a silent fallback
* empty index → `[]`, kept distinct from a failed call

**Right: verification table** (`python -m src.embed_index verify`)

| Check | Result |
| --- | --- |
| rows = manifest = source records ({{N_CHUNKS}}) | PASS |
| sampled text hashes match M1 | PASS |
| A and B `chunk_id` sets disjoint | PASS |
| self-retrieval rank-1 | PASS |
| reload in a fresh process | PASS |

**Footer:** `{{N_A}}` chunks in A · `{{N_B}}` in B · {{DIM}}-d {{MODEL}} ·
build {{BUILD_TIME}} · 19 offline tests

---

### Delivery notes

* Do **not** put a score like "Hit@5 = 92%" on these slides. M5 owns that number.
* If asked "why not Chroma/FAISS": corpus is thousands of chunks; exact search is
  sub-millisecond and removes ANN recall as a confounder between A and B.
* Have `python -m src.embed_index stats` output ready in a terminal as backup.
