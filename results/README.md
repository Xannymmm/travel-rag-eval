# results/

Owner: **M5**

| File | Contents |
|---|---|
| `per_question.csv` | One row per question per selected strategy: retrieved chunk IDs/scores, answer, citations, status, Hit@k, find-all evidence, and human labels |
| `summary.csv` | Counts and derived Hit@k, answer accuracy, refusal rate, and citation-validity rate |
| `ablation_hit_at_k.csv` | Retrieval-only A/B Hit@k for location weight 0 and M3's default |
| `synthetic_mock_per_question.csv` | Pipeline smoke fixture only; every row is marked `SYNTHETIC_NOT_FOR_REPORT` |
| `synthetic_mock_summary.csv` | Synthetic wiring checks only; never use as project performance results |
| `failure_analysis.md` | Real failure cases, error categories and explanations after the frozen run |

Mock outputs use `synthetic_mock_*.csv` names in `results/mock/` and never write
to `results/per_question.csv` or `results/summary.csv`. Run
`python -m src.validate_summary` to verify the summary against the per-question CSV.
Before M4 is called, `python -m src.evaluate --mode real --estimate-only`
reports the maximum possible LLM requests. A matching
`--approved-max-llm-calls N` is required to proceed.
