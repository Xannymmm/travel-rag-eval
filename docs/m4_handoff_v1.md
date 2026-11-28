# M4 handoff v1: generation with citations

组内沟通可先看[中文交接说明](m4_handoff_zh.md)。

Date: 2026-11-17. Provisional interface for M3/M5 review; not a completed integration.
No third-party review or approval is claimed. Commands assume repository root.

## Deliverables and entry point

- `src/generate.py`: `answer(question, retrieved_chunks, *, completion=None, retry_limit=2)`.
- `prompts/answer_v1.txt`: pinned system prompt; no prompt change in this handoff.
- `docs/generation.md`: implementation/configuration/error notes.
- `examples/m4_handoff_input_v1.json`: real-source development input.
- `examples/m4_handoff_output_v1.json`: actual hk01 result copied from the existing
  live run, NOT a new call and NOT a full-pipeline result.
- `examples/m4_candidate_qa_v1.jsonl`: 4 answerable candidate questions for M5.
- `docs/generation_validation_v1.md`: 3 supported / 2 refusal development checks.

## Dependencies and offline verification

Python 3.10+ and standard library only; no pip dependencies needed for M4.
The optional Keychain reader requires macOS; the generic API module is portable.

```bash
python3 -m unittest discover -s tests -v
```

Offline tests include synthetic model output. They do not regenerate saved example
files, read real keys, or call live APIs.

## M3: input contract

Pass a nonempty string question and a list of dictionaries. Each dictionary needs
nonempty strings `doc_id`, `chunk_id`, `text`. The pair of IDs must be unique within
this input. IDs currently accept ASCII letters, digits, underscores, periods and
hyphens. Additional fields (section, scores, source URLs) are ignored by generation.
Do not pass vectors instead of text. Keep source metadata available in M3/M5 for
resolving citations to the corpus. Agree final IDs before integration; these
`wv_hk_5431932` IDs are development fixtures, not M1's confirmed schema.

An empty list is a normal no-evidence case. Malformed chunks are an input error.
M3 retrieval failures must remain errors upstream; do not convert them to an empty
list and thereby report false insufficient_evidence.

## M3/M5: output contract

| Field | Meaning |
| --- | --- |
| answer | Displayable string with rendered [doc_id:chunk_id] references, or refusal/error text |
| citations | Unique list of objects containing doc_id and chunk_id |
| claims | Structured factual claims and their references; empty for refusal/error |
| status | answered / insufficient_evidence / error |
| attempts | Number of generation attempts, including the first; 0 for early return |
| error_code | Only for status=error; do not interpret as a no-answer case |

Error codes: invalid_input, configuration_error, prompt_error, api_error,
invalid_model_output. HTTP/service failures are sanitized as api_error; detailed
HTTP status/usage is not captured yet. Unknown refs and missing claim refs trigger
validation failure. Semantic entailment and completeness are NOT checked by code.
`answered` means local validation passed, not that correctness is guaranteed.

## Calling the module from the pipeline

Configure the FULL HTTPS Chat Completions URL, model and API key through the local
process environment: LLM_API_URL, LLM_MODEL, LLM_API_KEY. Do not print the key.
The generic function does not automatically read the macOS profile or config.yaml.

```python
import json
from pathlib import Path
from src.generate import answer

sample = json.loads(Path('examples/m4_handoff_input_v1.json').read_text())
result = answer(sample['question'], sample['retrieved_chunks'], retry_limit=0)
# M3 replaces the sample with its real query/retrieval output.
# M5 saves question ID, A/B stream, retrieved chunks, result and configuration.
```

Without configuration this returns configuration_error before a network call.
retry_limit=0 means at most one request; default 2 permits up to three requests for
invalid model output. API exceptions are not automatically retried. Choose and
freeze this setting with M5 before experiments; it affects usage and results.

For the user's existing macOS setup:

```bash
python3 scripts/run_deepseek.py --check
python3 scripts/run_deepseek.py --input examples/m4_handoff_input_v1.json
```

The first reads Keychain only. The second makes at most one PAID API request.
Other members create their own local ignored .env.deepseek.json with
keychain_service/keychain_account pointing at their own item; never copy secrets.
The launcher fixes official DeepSeek endpoint/model and sets process environment.
It is a CLI convenience, not a required wrapper for M3's Python interface.

## M5: candidate questions and scoring

The first 3 candidates reuse the already tested answerable cases. Candidate 4 is
new, evidence-checked but NOT API-tested; it shares a source chunk with candidate 2
and needs diversity review. All four are proposals, not the final test set.
Gold evidence includes original excerpt, section and permanent revision URL.
Replace development IDs with mappings to M1's actual A/B chunks after corpus freeze.

The 2 no-answer development questions are separate from these four candidates.
They are unanswerable only within the 3 supplied excerpts, not necessarily within
the entire Hong Kong article. Do not blindly label them out-of-corpus in a larger KB.

Record input chunks actually supplied to generation. Score retrieval separately
from generation, and distinguish absent retrieval evidence from generation refusal
when evidence was available. Run failures must not be silently removed from scoring.
Preserve existing live records, source/prompt hashes and simulated-case labels.

## Integration checklist (not yet completed)

- [ ] M3 confirms field names, ID format, uniqueness and sample output.
- [ ] M3/M2 confirm retrieval failures are distinct from no hits.
- [ ] Team confirms provider/model/parameters and config.yaml ownership/wiring.
- [ ] M5 reviews 4 candidate QAs, source validity and diversity; maps gold evidence.
- [ ] Another member runs offline tests and then an authorized real entry call.
- [ ] At least 3 supported and 2 appropriate no-answer cases through actual retrieval.
- [ ] M5 independently checks claims and refs; records failures and A/B context.
- [ ] M4 writes report/slides/speech from final evidence.

## Source-derived materials

Wikivoyage contributors, Hong Kong revision 5431932:
https://en.wikivoyage.org/w/index.php?oldid=5431932&title=Hong_Kong .
Author history: https://en.wikivoyage.org/w/index.php?title=Hong_Kong&action=history .
CC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/ .
Changes: selected excerpts, removed HTML, normalized whitespace, prepended headings;
source-derived fixture text and answer text are provided under CC BY-SA 4.0.
This notice does not relicense unrelated project code.
