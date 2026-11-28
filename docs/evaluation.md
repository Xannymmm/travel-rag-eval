# M5 Evaluation Protocol and Results

## Question set

The frozen question set is `data/eval/qa.jsonl` (version `v1`). It contains 29 questions: 24 answerable questions (four M1 candidate questions and 20 M3 source-anchored questions) and five questions labelled unanswerable. The M1 candidate questions overlap with the M3 retrieval tuning set; their exclusion is reported separately below.

## Scoring

Hit@5 is 1 when at least one of the first five retrieved chunks covers a gold evidence item; a multi-evidence question also records whether all its gold evidence items were retrieved. Answer correctness is a manual binary label: 1 requires all key facts to be complete and correct; all other outcomes score 0. Answerable refusals score 0, and runtime errors remain in the answer-accuracy denominator. The preserved historical M1_Q01/A network error is replaced for effective summary calculations by its appended `result_use=补跑` row. Unanswerable questions are assessed separately by refusal rate; their `human_correct` values remain blank. Citation validity checks whether cited IDs appeared in that run's retrieved chunks; it does not establish semantic support.

Scoring was done by one person. Claude assisted with the initial scoring, which a group member adopted; there was no independent double scoring. See `results/scoring_provenance.md`.

## Frozen evaluation configuration

| Setting | Value |
|---|---|
| Corpus | Four English Wikivoyage documents in the checked-in M1 corpus |
| Embedding | FastEmbed; `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Retrieval | `location_weight=8.0`; `top_k=5`; Hybrid BM25 with semantic weight 0.55 |
| Generation | `answer_v1`; `max_tokens=512`; thinking disabled; JSON output; `retry_limit=0` |
| Temperature | Not applicable; not sent to DeepSeek |

The shared `config.yaml` on the integrated M5 branch now describes the actual four English Wikivoyage documents; the earlier M2 branch snapshot contained stale HKTB/`en-zh` metadata and must not overwrite the corrected shared config during merge. The run used the actual M1 corpus. The embedding model name and remaining run settings are recorded in the `run_config` field in the result CSVs.

## Integrated runtime configuration

The real evaluation runner passes `generation.provider`, `generation.max_tokens`,
`generation.temperature` and `generation.retry_limit` from the shared YAML config
into M4's `answer()`. Configuration is validated before the M2 vector backend is
opened. The dataset validator and real runner both require at least 20 answerable
and five unanswerable questions by default; use `--min-unanswerable 0` only for
a deliberately different dataset. The estimate-only mode performs retrieval and
prints the maximum request count but does not call M4. A live run requires the
exact `--approved-max-llm-calls N` bound.

## Scripts and rerun commands

The commands were verified from the repository root with Python 3.10–3.12 (the supported CI matrix). Set the interpreter once in PowerShell:

```powershell
$py = 'python'
```

```powershell
& $py -m src.validate_eval_set --questions data/eval/qa.jsonl --min-answerable 20 --min-unanswerable 5
```

Checks question structure, evidence anchors, and A/B chunk mappings without calling an LLM.

```powershell
& $py -m src.evaluate --mode mock --questions data/eval/qa.jsonl --output-dir results/mock
```

Runs synthetic fixtures to check the evaluation pipeline. Output is marked synthetic and is not report data.

```powershell
& $py -m src.evaluate --mode real --questions data/eval/qa.jsonl --config config.yaml --strategy both --top-k 5 --min-answerable 20 --retry-limit 0 --approved-max-llm-calls 58 --output-dir results
```

Runs real retrieval and generation. The recorded full-run command used this configuration and produced the CSV results below. Re-running it can call the configured LLM; the request ceiling is 58. Do not rerun without current authorization for those calls.

```powershell
& $py -m src.evaluate_ablation --questions data/eval/qa.jsonl --config config.yaml --top-k 5 --output results/ablation_hit_at_k.csv
```

Runs retrieval-only A/B location-weight ablation; it does not call an LLM.

```powershell
& $py -m src.rebuild_summary --per-question results/per_question.csv --summary results/summary.csv
& $py -m src.validate_summary --per-question results/per_question.csv --summary results/summary.csv
```

`rebuild_summary.py` reconstructs summary metrics from the per-question rows, selecting the appended tagged rerun as the effective row while retaining superseded errors in historical-error fields. `validate_summary.py` independently checks the stored summary against a recomputation from the per-question file.

## Recorded results

Values below are copied from the `A`, `B`, and `M1_Q01-Q04 excluded (20 answerable)` rows of `results/summary.csv`. Hit@5 uses 24 answerable questions for A/B and 20 for the exclusion row. Answer accuracy uses the manually labelled answerable cases; the run records 24 labels for each full stream and 20 for each exclusion row.

| Summary row | Hit@5 | Answer accuracy | Unanswerable refusal rate | Citation validity |
|---|---:|---:|---:|---:|
| A | 23/24 (0.9583) | 22/24 (0.9167) | 3/5 (0.6) | 29/29 (1.0) |
| B | 15/24 (0.625) | 16/24 (0.6667) | 4/5 (0.8) | 29/29 (1.0) |
| Excluding M1_Q01–Q04 | A: 19/20 (0.95); B: 11/20 (0.55) | A: 19/20 (0.95); B: 12/20 (0.6) | Not applicable | Not reported |

The retrieval-only ablation CSV records these Hit@5 values: with `location_weight=0`, A was 22/24 (0.9167) and B was 17/24 (0.7083); with the M3 default `location_weight=8.0`, A was 23/24 (0.9583) and B was 15/24 (0.625). The observed direction differs between A and B. These figures come from `results/ablation_hit_at_k.csv`, not from the summary CSV.

## Result files

- `results/per_question.csv`: one row per question and strategy, including retrieval, answer, citations, status, metrics, manual labels, notes, and run configuration. The original M1_Q01/A `network_error` row remains. Its later appended `result_use=补跑` row records the single retry and is used for effective metrics; the original row is retained as history.
- `results/summary.csv`: aggregate metrics rebuilt from the per-question data, including the separately labelled M1 exclusion row.
- `results/ablation_hit_at_k.csv`: retrieval-only location-weight ablation results.
- `results/failure_cases.md` and `results/failure_analysis.docx`: factual case records for manual review.
- `results/scoring_provenance.md`: scorer and scoring-method disclosure.

## Known limitations

- The sample is small: the evaluation set has 24 answerable questions and five unanswerable questions.
- The 20 M3 source-anchored questions were authored by the same member who implemented the retrieval module.
- M1_Q01–Q04 overlap with the M3 retrieval tuning set; the summary includes a separate row excluding those four questions.
- Answer correctness was scored by one person, with Claude-assisted initial scoring adopted by a group member; no independent double scoring was performed.
- The corpus contains only four English Wikivoyage documents; conclusions should not be generalized to HKTB or Chinese-language sources. The integrated shared config has been corrected to this corpus scope.
- In the location-weight ablation, A Hit@5 changed from 0.9167 at weight 0 to 0.9583 at weight 8.0, while B changed from 0.7083 to 0.625. These are observed values; no cause is assigned here.
- M5_U02 asks for a *current 2026* Disneyland admission price and M5_U03 asks for current Octopus amounts. The frozen corpus contains historical/undated figures but does not establish that they are current; the unanswerable labels are therefore based on the temporal requirement. Reviewers should preserve that wording and judge refusal against it rather than treating any historical number as a current answer.
