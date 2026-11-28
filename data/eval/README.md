# data/eval/

Owner: **M5**

`qa.jsonl`, one reviewed question per line:

```json
{"qid":"q01","question":"...","reference_answer":"...","answerable":true,
 "gold_evidence":[{"doc_id":"DOC01","location":"Districts","text":"exact source quote",
   "chunk_ids_A":["DOC01_A_0002"],"chunk_ids_B":["DOC01_B_0001"]}]}
```

At least 20 answerable questions are required. About five unanswerable questions
are useful for a separate refusal check; they must have `"answerable": false` and
empty or missing `gold_evidence`.

Use the same source evidence for both strategies. Keep quoted evidence exact and
locatable in the frozen M1 source. Explicit A/B IDs must exist and belong to the
same document. `python -m src.validate_eval_set` checks structure and mappings;
passing it does not prove that the evidence entails the answer, so a second member
must review the reference answer and gold evidence.

`qa.jsonl` is the M5 evaluation set for the currently checked-in four-document
M1 corpus: 24 answerable questions (the four M1 candidates plus 20 M3
source-anchored supplemental candidates) and five corpus-absent refusal
questions. Its evidence mappings pass the structural/text-anchor validator;
human review of question clarity, answer entailment, and the negative-set absence
claims remains part of the evaluation handoff. It does not represent HKTB or
Chinese-language coverage, which is absent from the current M1 snapshot.

`m1_candidate_qa_mapped.jsonl`, M3 supplemental diagnostics and M4 candidate
file remain source inputs; the frozen evaluation file is `qa.jsonl`.
