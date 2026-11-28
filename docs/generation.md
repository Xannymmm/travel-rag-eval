# M4 generation: provisional interface v1

Status: integrated M4 contract. M3's official workflow sends real M1/M2 retrieved chunks through this actual `answer()` implementation with an explicitly synthetic callback (no paid request); M5 PR #5 separately records a live 29-question evaluation. M4's transport errors are categorized safely, and M3 passes the shared generation configuration.
Python 3.10+; standard library only.

## Contract

`from src.generate import answer`

`answer(question, retrieved_chunks)` returns a dictionary with `answer` (str),
`citations` (list of `{doc_id, chunk_id}`), `claims` (list), `status`, and `attempts`.
Statuses: `answered`, `insufficient_evidence`, `error`; errors also have `error_code`.
Each input chunk must have nonempty string `doc_id`, `chunk_id`, `text`.
IDs currently allow ASCII letters, numbers, underscore, period and hyphen only.
Duplicate document/chunk pairs are rejected. Extra retrieval fields are ignored.
The M1 A/B ID convention has been checked against the M4 validator. M3's `main.py` passes this exact three-field projection and does not import M4 for retrieval-only use.

An empty list produces a local refusal without an API call. Nonempty evidence
requires the model to decide sufficiency. Each generated claim needs at least one
valid reference. The module renders `[doc_id:chunk_id]` markers from validated refs.
Unknown IDs, uncited claims, malformed JSON and truncated API completions fail closed.
This validates structure and identifier membership, NOT semantic entailment.
M5 must check whether each source supports the claim and whether claims are atomic.
A refusal may be wrong too: it is not a correctness guarantee.

## Generic service configuration

Set `LLM_API_URL` to the FULL HTTPS Chat Completions endpoint,
`LLM_MODEL` to a supported model, and `LLM_API_KEY` locally via environment variables.
Do not send keys in chat or commit them. Nothing defaults to a paid endpoint.
The adapter sends messages, the configured `max_tokens`, and `stream=false`.
For non-DeepSeek providers it also sends the configured temperature; DeepSeek Flash
non-thinking mode omits temperature because the provider fixes it. The provider,
max_tokens and temperature are passed through the shared `generation` config.
A service/model must support these fields and the choices/message response shape;
other APIs need an adapter. API timeout is 30 seconds per attempt.
It rejects redirects and non-stop finish reasons. Transport/API errors are returned
as sanitized categories (for example `http_429`, `timeout`, `tls_error`,
`network_error`, `invalid_api_json`, or `incomplete_response`) without exposing
response bodies, endpoint details, or credentials. No transport/API errors are
automatically retried. Default retry_limit=2 allows at most 3 calls on invalid model JSON/citations;
use retry_limit=0 for one call. Retries can incur service charges.

Prompt is pinned to `prompts/answer_v1.txt`. M3's shared entry point loads
`generation.provider`, `generation.max_tokens`, `generation.temperature` and
`generation.retry_limit` from `config.yaml`, and passes the supported settings to
`answer()`. The model name and endpoint/key remain in `LLM_MODEL`,
`LLM_API_URL` and `LLM_API_KEY` environment variables; never store the key in YAML.
Do not run full corpus batches before checking model context limits and cost.

Protocol reference: https://developers.openai.com/api/docs/guides/structured-outputs
The adapter requests JSON in the prompt and validates locally; it does not assume
that every compatible service supports provider-specific structured output options.

## Offline verification

Run `python3 -m unittest discover -s tests -p 'test_generation.py' -v` from repo root.
These are injected synthetic responses, not real LLM or retrieval quality results.
`examples/generation_cases.jsonl` contains saved examples labelled simulated.
Tests do not rewrite this file. It must not be used as real performance evidence in the report.

Remaining: M5/human reviewers should independently assess claim-level source support,
atomicity, completeness and refusal correctness on the recorded real run. The 29-question
M5 results are not a blind benchmark: the 20 supplemental questions were authored by
the M3 implementer, and answer scoring used one scorer with Claude-assisted initial review.
The M3 entry point, real retrieved-chunk handoff, offline integration tests and API
error classification are now connected; no claim of perfect factual grounding is made.

## DeepSeek with macOS Keychain

The user selected the official DeepSeek platform. The local launcher
`scripts/run_deepseek.py` reads one explicitly named generic password from Keychain.
Personal item identifiers live in ignored `.env.deepseek.json`, not in shared config.
This profile contains `keychain_service` and `keychain_account` strings, never the key.
Other members create their own local profile and Keychain item.

- `python3 scripts/run_deepseek.py --check`: checks Keychain access, no API call.
- `python3 scripts/run_deepseek.py --input PATH`: reads a JSON object containing
  `question` and `retrieved_chunks`; performs at most one generation request.

The launcher pins the endpoint to `https://api.deepseek.com/chat/completions` and
model to `deepseek-flash`; credentials cannot be redirected by changing a profile URL.
The DeepSeek adapter disables thinking and requests JSON output. It omits temperature
because Flash non-thinking temperature is provider-fixed; do not report temperature=0
for this path. Prompt and local validation still apply. No web tools are enabled.

Official protocol/model references (checked 2026-11-17):
https://api-docs.deepseek.com/ and https://api-docs.deepseek.com/api/create-chat-completion/ .
Keychain read verification succeeded locally. Two live API smoke calls subsequently passed (see below).
Run all offline checks with `python3 -m unittest discover -s tests -v`.

## Live smoke results: 2026-11-17

`examples/generation_live_smoke.jsonl` records two real DeepSeek API responses
on synthetic museum evidence, with no vector retrieval. Each used one call, no retry.
The supported question returned two factual claims whose sole cited chunk supports
both. It also included a supported but unasked entrance detail. The price question
returned insufficient_evidence because the supplied chunk has no admission price.
Both contract checks passed; manually checked semantic support for this tiny fixture.
This is NOT accuracy or Hit@k measurement and does not satisfy the full task acceptance.
Exact token use/cost and resolved backend model revision were not captured.

`scripts/smoke_deepseek.py` runs these two paid smoke requests; it refuses to overwrite
an existing result before making calls. Results are separate from simulated test cases.

## Real-source development validation

Five live calls over three fixed Wikivoyage excerpts have now completed: three
supported answers and two appropriate refusals. See `generation_validation_v1.md`
for source attribution, question/results/review files and limits. This supersedes
the earlier pending real-source checks for this tiny manually supplied fixture only.
M1-corpus validation, M3 retrieval integration, independent review and formal
evaluation are still outstanding.

## Handoff

See `m4_handoff_v1.md` for dependency/setup instructions, direct Python and CLI calls,
input/output examples, error semantics, 4 candidate QAs and pending integration checks.
