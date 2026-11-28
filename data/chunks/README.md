# data/chunks/

Owner: **M1**

Two JSONL files, one chunk per line:

```json
{"chunk_id": "A_00001", "doc_id": "doc01", "text": "...", "source": "lecture1.pdf",
 "location": "p.3", "strategy_id": "A"}
```

- `chunk_id` must be unique and carry the A/B prefix.
- `location` must allow going back to the original (page, section or char range).
