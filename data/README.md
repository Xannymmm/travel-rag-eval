# data/

| Path | Owner | Contents |
|---|---|---|
| `manifest.csv` | **M1** | doc_id, title, source,原文位置, corpus version |
| `clean/` | **M1** | Cleaned plain text, one file per document |
| `chunks/A.jsonl`, `chunks/B.jsonl` | **M1** | Two chunking strategies, one JSON object per line |
| `eval/qa.jsonl` | **M5** | >= 20 answerable QA pairs plus no-answer questions |

Large files (raw PDFs, full cleaned text over ~5 MB) are shared through the
group chat, not committed. Commit a small sample so others can check the
format, e.g. `chunks/A_sample.jsonl` with the first 10 lines.
