# M4 development validation v1 — 2026-11-17

## Outcome

Three answerable cases produced correct supported answers with valid citations;
two questions unanswerable from the supplied excerpts produced insufficient_evidence.
Each used one live DeepSeek call with no retry. All five local status/citation checks
passed, followed by an assistant review of every claim against the frozen excerpts.
This is a development check, not an independent team review or final accuracy claim.

## Evidence and reproducibility

Source: [Hong Kong, Wikivoyage, revision 5431932](https://en.wikivoyage.org/w/index.php?oldid=5431932&title=Hong_Kong).
Three excerpts from Districts, with district headings prepended and whitespace
normalized, are in `examples/wikivoyage_m4_fixture_v1.json`. Source revision,
attribution, licence, retrieval time and original HTML SHA256 are recorded there.
The full HTML snapshot is preserved separately in local project materials.

The question set and reference evidence were saved BEFORE generation:
`examples/wikivoyage_m4_questions_v1.jsonl`. All five cases receive the same three
manually selected chunks. There is no query embedding, vector retrieval or A/B
chunking here. The two refusal questions are outside this mini knowledge base;
we did not establish that the full source article lacks these answers.

Raw results: `examples/wikivoyage_m4_live_v1.jsonl`.
Assistant semantic review: `examples/wikivoyage_m4_review_v1.jsonl`.
Raw records retain semantic_review=pending from collection; the separate review file
records the completed review without changing the original responses.

| Case | Question focus | Expected | Observed | Evidence/review |
| --- | --- | --- | --- | --- |
| hk01 | Kowloon location relative to Hong Kong Island | answered | answered | kowloon; supported |
| hk02 | District containing airport, Disneyland and cable car | answered | answered | lantau; supported |
| hk03 | Types of places in New Territories | answered | answered | new_territories; all five categories preserved |
| hk04 | Tomorrow's Disneyland admission price | insufficient_evidence | insufficient_evidence | absent from supplied chunks; no citations |
| hk05 | Tomorrow's last Central–Mui Wo ferry | insufficient_evidence | insufficient_evidence | absent from supplied chunks; no citations |

Settings: official DeepSeek Chat Completions endpoint, requested model deepseek-flash,
thinking disabled, JSON output, answer_v1, max_tokens=512, retry_limit=0.
Temperature omitted; actual sampling is provider-controlled. Fixture, question-set
and prompt hashes are saved in each result. No web tools were enabled.
Usage/cost and resolved backend model revision were not captured. The requested
model alias may change over time; exact text reproduction is not guaranteed.

## Running

From repository root: `python3 scripts/validate_wikivoyage_m4.py`.
Requires the existing local Keychain profile and API access. This makes up to FIVE
paid API calls. It refuses to run if its result file exists; preserve evidence before
any deliberate new run, and version the question set/results for further experiments.
`python3 -m unittest discover -s tests -v` runs the separate offline tests without API calls.

## Limits and remaining work

- Only short English excerpts and easy direct questions; no multi-document conflicts,
  long-context stress test, repeated trials or prompt-injection validation.
- Original preselected evidence bypasses retrieval; Hit@k cannot be computed from this run.
- References are structurally checked in code; semantic support was checked by the
  assistant on these cases, not guaranteed by the program.
- Neither the 20-question formal evaluation nor final M4 integration is complete.
- Next: agree doc_id/chunk_id and output schema with M3/M5; rerun on M1 official chunks
  through M3's entry; obtain another member's review and prepare report/slides/speech.

## Attribution and licence

The fixture excerpts are adapted from “Hong Kong” by Wikivoyage contributors.
[Author history](https://en.wikivoyage.org/w/index.php?title=Hong_Kong&action=history).
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Changes: selection, HTML removal, whitespace normalization and prepended headings.
The source-derived fixture and source-derived answer text are provided under
CC BY-SA 4.0; this notice does not assign that licence to unrelated project code.
[Wikivoyage reuse instructions](https://en.wikivoyage.org/wiki/Wikivoyage:How_to_re-use_Wikivoyage_guides).
This is a frozen document experiment, not current travel advice.
