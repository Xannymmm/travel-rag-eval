"""M5 A/B evaluation runner with a deliberately marked synthetic mock mode.

The real mode calls M3 once per question/stream, then M4 for non-empty retrieval
results. It never calls M4 until the estimated maximum number of live requests has
been explicitly acknowledged on the command line. Answer correctness is a manual
label; this script does not infer correctness from string similarity.

Synthetic smoke run (no project files or network required)::

    python -m src.evaluate --mode mock --output-dir tmp/m5-mock

Validate and estimate real-call count without invoking M4::

    python -m src.evaluate --mode real --estimate-only

After reviewing/approving the displayed maximum, run real evaluation with the
matching ``--approved-max-llm-calls N`` value. The exact live-call upper bound
accounts for M4's configured retry limit.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from numbers import Real
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from src.validate_eval_set import (
    DatasetError,
    load_chunk_index,
    map_evidence,
    read_jsonl,
    validate_questions,
)


def _mock_fixture() -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Dict[str, Any]]]]:
    """Small deterministic fixture used only to exercise the runner plumbing."""
    questions = [
        {
            "qid": "MOCK_Q01",
            "question": "What is the synthetic demo color?",
            "reference_answer": "Blue.",
            "answerable": True,
            "gold_evidence": [{
                "doc_id": "MOCK_DOC",
                "location": "synthetic fixture",
                "text": "The synthetic demo color is blue.",
                "chunk_id_A": "MOCK_A_001",
                "chunk_id_B": "MOCK_B_001",
            }],
        },
        {
            "qid": "MOCK_Q02",
            "question": "What is the synthetic demo admission price?",
            "reference_answer": "Not in the synthetic fixture.",
            "answerable": False,
            "gold_evidence": [],
        },
    ]
    def chunk(strategy: str, text: str) -> Dict[str, Any]:
        return {
            "chunk_id": "MOCK_{}_001".format(strategy),
            "doc_id": "MOCK_DOC",
            "text": text,
            "source": "synthetic://m5-mock",
            "location": "synthetic fixture",
            "strategy_id": strategy,
        }
    chunks = {
        "A": {"MOCK_A_001": chunk("A", "The synthetic demo color is blue.")},
        "B": {"MOCK_B_001": chunk("B", "The synthetic demo color is blue.")},
    }
    return questions, chunks


def _mock_retrieve(question: Mapping[str, Any], stream: str, top_k: int) -> List[Dict[str, Any]]:
    if question["qid"] == "MOCK_Q01" and stream == "A":
        return [{
            "rank": 1,
            "doc_id": "MOCK_DOC",
            "chunk_id": "MOCK_A_001",
            "strategy_id": "A",
            "text": "The synthetic demo color is blue.",
            "source": "synthetic://m5-mock",
            "location": "synthetic fixture",
            "score": 0.99,
        }][:top_k]
    # Deliberately simulate a B miss and an out-of-fixture question.
    return []


def _mock_answer(question: str, chunks: List[Dict[str, str]]) -> Dict[str, Any]:
    if not chunks:
        return {
            "answer": "No evidence was retrieved. [SYNTHETIC MOCK]",
            "claims": [], "citations": [], "status": "insufficient_evidence",
            "attempts": 0, "synthetic_mock": True,
        }
    item = chunks[0]
    return {
        "answer": "[SYNTHETIC MOCK] The demo color is blue. [{}:{}]".format(
            item["doc_id"], item["chunk_id"]),
        "claims": [{"text": "The demo color is blue.", "citations": [{
            "doc_id": item["doc_id"], "chunk_id": item["chunk_id"]}]}],
        "citations": [{"doc_id": item["doc_id"], "chunk_id": item["chunk_id"]}],
        "status": "answered", "attempts": 0, "synthetic_mock": True,
    }


def _read_scores(path: Optional[Path]) -> Dict[Tuple[str, str], int]:
    """Load optional manual correctness labels: qid,stream,correct (0 or 1)."""
    if path is None:
        return {}
    scores: Dict[Tuple[str, str], int] = {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row_no, row in enumerate(csv.DictReader(handle), 2):
                qid = row.get("qid", "").strip()
                stream = row.get("stream", "").strip().upper()
                value = row.get("correct", "").strip()
                if not qid or stream not in {"A", "B"} or value not in {"0", "1"}:
                    raise DatasetError("{}:{}: expected qid, stream A/B, correct 0/1".format(path, row_no))
                key = (qid, stream)
                if key in scores:
                    raise DatasetError("{}:{}: duplicate manual score for {} {}".format(path, row_no, qid, stream))
                scores[key] = int(value)
    except OSError as exc:
        raise DatasetError("cannot read manual score file {}: {}".format(path, exc)) from exc
    return scores


def _run_rows(
    questions: Sequence[Mapping[str, Any]],
    indexes: Mapping[str, Mapping[str, Mapping[str, Any]]],
    retrieve_fn: Callable[[Mapping[str, Any], str, int], List[Dict[str, Any]]],
    answer_fn: Callable[[str, List[Dict[str, str]]], Mapping[str, Any]],
    mappings: Mapping[str, Mapping[str, Sequence[str]]],
    *,
    top_k: int,
    mode: str,
    strategies: Sequence[str] = ("A", "B"),
    run_config: Optional[Mapping[str, Any]] = None,
    manual_scores: Optional[Mapping[Tuple[str, str], int]] = None,
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    manual_scores = manual_scores or {}
    for question in questions:
        qid = question["qid"]
        answerable = bool(question["answerable"])
        for stream in strategies:
            gold_ids = list(mappings.get(qid, {}).get(stream, []))
            hits: List[Dict[str, Any]] = []
            result: Mapping[str, Any] = {}
            run_error = ""
            try:
                hits = retrieve_fn(question, stream, top_k)
                generation_chunks = [
                    {key: hit[key] for key in ("doc_id", "chunk_id", "text")}
                    for hit in hits
                ]
                result = answer_fn(str(question["question"]), generation_chunks)
                if not isinstance(result, Mapping):
                    raise TypeError("M4 answer() did not return an object")
            except Exception as exc:
                run_error = "{}: {}".format(type(exc).__name__, exc)
                result = {"answer": "", "citations": [], "status": "error", "attempts": 0}

            gold_pairs = {
                (str(indexes[stream][chunk_id].get("doc_id", "")), chunk_id)
                for chunk_id in gold_ids if chunk_id in indexes[stream]
            }
            retrieved_pairs = {
                (str(hit.get("doc_id", "")), str(hit.get("chunk_id", "")))
                for hit in hits[:top_k]
            }
            hit_at_k = int(bool(gold_pairs & retrieved_pairs)) if answerable else ""
            evidence_items = question.get("gold_evidence", []) if answerable else []
            evidence_item_hits = []
            for evidence in evidence_items if isinstance(evidence_items, list) else []:
                ids = evidence.get("chunk_ids_{}".format(stream), []) if isinstance(evidence, Mapping) else []
                evidence_item_hits.append(bool(set(ids) & {str(hit.get("chunk_id", "")) for hit in hits[:top_k]}))
            find_all = int(bool(evidence_item_hits) and all(evidence_item_hits)) if len(evidence_item_hits) > 1 else ""
            correctness = manual_scores.get((qid, stream), "") if answerable and mode == "real" else ""
            status = str(result.get("status", "error"))
            refusal_correct: Any = (int(status == "insufficient_evidence")
                                    if not answerable and status != "error" else "")
            citations = result.get("citations", [])
            allowed_pairs = {
                (str(hit.get("doc_id", "")), str(hit.get("chunk_id", "")))
                for hit in hits[:top_k]
            }
            citation_pairs = set()
            citation_shape_ok = isinstance(citations, list)
            if citation_shape_ok:
                for citation in citations:
                    if not isinstance(citation, Mapping):
                        citation_shape_ok = False
                        break
                    citation_pairs.add((str(citation.get("doc_id", "")),
                                        str(citation.get("chunk_id", ""))))
            claim_pairs = set()
            claims = result.get("claims", [])
            if status == "answered" and isinstance(claims, list):
                for claim in claims:
                    if not isinstance(claim, Mapping) or not isinstance(claim.get("citations"), list):
                        citation_shape_ok = False
                        continue
                    for citation in claim["citations"]:
                        if not isinstance(citation, Mapping):
                            citation_shape_ok = False
                            continue
                        claim_pairs.add((str(citation.get("doc_id", "")),
                                         str(citation.get("chunk_id", ""))))
            if status == "answered":
                citations_valid: Any = bool(citation_shape_ok and citation_pairs and
                                             citation_pairs == claim_pairs and
                                             claim_pairs <= allowed_pairs)
            elif status == "insufficient_evidence":
                citations_valid = bool(citation_shape_ok and not citation_pairs and
                                       isinstance(claims, list) and not claims)
            else:
                citations_valid = ""
            output.append({
                "run_mode": mode,
                "qid": qid,
                "strategy": stream,
                "stream": stream,
                "run_config": json.dumps(dict(run_config or {}), ensure_ascii=False, sort_keys=True),
                "answerable": answerable,
                "question": question.get("question", ""),
                "gold_chunk_ids": json.dumps(gold_ids, ensure_ascii=False),
                "gold_doc_chunk_pairs": json.dumps(sorted(gold_pairs), ensure_ascii=False),
                "retrieved": json.dumps(hits[:top_k], ensure_ascii=False),
                "retrieved_chunk_ids": json.dumps([hit.get("chunk_id") for hit in hits[:top_k]], ensure_ascii=False),
                "retrieved_scores": json.dumps([hit.get("score") for hit in hits[:top_k]], ensure_ascii=False),
                "answer": result.get("answer", ""),
                "citations": json.dumps(citations, ensure_ascii=False),
                "status": status,
                "citations_valid_for_retrieval": citations_valid,
                "attempts": result.get("attempts", ""),
                "error_code": result.get("error_code", ""),
                "run_error": run_error,
                "hit_at_k": hit_at_k,
                "find_all_evidence_at_k": find_all,
                "human_correct": correctness,
                "notes": "",
                "LLM预评分（仅供参考）": "",
                "refusal_correct": refusal_correct,
                "result_use": "SYNTHETIC_NOT_FOR_REPORT" if mode == "synthetic_mock" else "REAL_RUN_REQUIRES_HUMAN_REVIEW",
            })
    return output


def _write_outputs(rows: Sequence[Mapping[str, Any]], output_dir: Path, mode: str) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = "synthetic_mock" if mode == "synthetic_mock" else ""
    per_question = output_dir / ("{}_per_question.csv".format(tag) if tag else "per_question.csv")
    summary_path = output_dir / ("{}_summary.csv".format(tag) if tag else "summary.csv")
    fields = list(rows[0].keys()) if rows else [
        "run_mode", "qid", "strategy", "stream", "run_config", "answerable", "question", "gold_chunk_ids", "gold_doc_chunk_pairs",
        "retrieved", "retrieved_chunk_ids", "retrieved_scores", "answer", "citations", "status", "citations_valid_for_retrieval", "attempts", "error_code",
        "run_error", "hit_at_k", "find_all_evidence_at_k", "human_correct", "notes", "LLM预评分（仅供参考）", "refusal_correct", "result_use",
    ]
    with per_question.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summaries = []
    for stream in sorted({str(row.get("strategy", row.get("stream", ""))) for row in rows}):
        items = [row for row in rows if row.get("strategy", row.get("stream")) == stream]
        answerable = [row for row in items if row["answerable"]]
        unanswerable = [row for row in items if not row["answerable"]]
        unanswerable_completed = [row for row in unanswerable if row.get("status") != "error"]
        errors = [row for row in items if row.get("status") == "error" or row.get("run_error")]
        hits = sum(int(row["hit_at_k"]) for row in answerable)
        labels = [int(row["human_correct"]) for row in answerable
                  if row.get("human_correct") in (0, 1, "0", "1")]
        refused = sum(1 for row in unanswerable_completed if row.get("status") == "insufficient_evidence")
        citation_checked = [row for row in items if row.get("citations_valid_for_retrieval") in (True, False, 0, 1, "0", "1")]
        citation_valid = sum(1 for row in citation_checked if row.get("citations_valid_for_retrieval") in (True, 1, "1"))
        summaries.append({
            "run_mode": mode,
            "result_use": "SYNTHETIC_NOT_FOR_REPORT" if mode == "synthetic_mock" else "REAL_RUN_REQUIRES_HUMAN_REVIEW",
            "stream": stream,
            "run_config": items[0].get("run_config", "{}") if items else "{}",
            "n_answerable": len(answerable),
            "n_unanswerable": len(unanswerable),
            "error_count": len(errors),
            "unanswerable_error_count": sum(1 for row in unanswerable if row.get("status") == "error" or row.get("run_error")),
            "error_qids": json.dumps([{"qid": row.get("qid"), "error_code": row.get("error_code", ""),
                                        "run_error": row.get("run_error", "")} for row in errors], ensure_ascii=False),
            "hit_at_k_numerator": hits,
            "hit_at_k_denominator": len(answerable),
            "hit_at_k": round(hits / float(len(answerable)), 4) if answerable else "",
            "answer_accuracy_numerator": sum(labels) if labels else "",
            "answer_accuracy_denominator": len(answerable),
            "answer_accuracy": round(sum(labels) / float(len(answerable)), 4) if len(labels) == len(answerable) and answerable else "PENDING_MANUAL_LABELS",
            "manual_correctness_labels": len(labels),
            "refusal_correct_numerator": refused,
            "refusal_correct_denominator": len(unanswerable_completed),
            "refusal_rate": round(refused / float(len(unanswerable_completed)), 4) if unanswerable_completed else "",
            "citation_valid_numerator": citation_valid,
            "citation_valid_denominator": len(citation_checked),
            "citation_valid_rate": round(citation_valid / float(len(citation_checked)), 4) if citation_checked else "",
        })
    # One compact line reports held-out answerable Hit@k with M1's four tuning
    # questions removed; both strategy rates share the same output row.
    heldout = [row for row in rows if row["answerable"] and row["qid"] not in
               {"M1_Q01", "M1_Q02", "M1_Q03", "M1_Q04"}]
    heldout_a = [row for row in heldout if row.get("strategy", row.get("stream")) == "A"]
    heldout_b = [row for row in heldout if row.get("strategy", row.get("stream")) == "B"]
    heldout_hits_a = sum(int(row["hit_at_k"]) for row in heldout_a)
    heldout_hits_b = sum(int(row["hit_at_k"]) for row in heldout_b)
    heldout_labels_a = [int(row["human_correct"]) for row in heldout_a if row.get("human_correct") in (0, 1, "0", "1")]
    heldout_labels_b = [int(row["human_correct"]) for row in heldout_b if row.get("human_correct") in (0, 1, "0", "1")]
    heldout_denominator = len({row["qid"] for row in heldout})
    summaries.append({
        "run_mode": mode,
        "result_use": "SYNTHETIC_NOT_FOR_REPORT" if mode == "synthetic_mock" else "REAL_RUN_REQUIRES_HUMAN_REVIEW",
        "stream": "M1_Q01-Q04 excluded (20 answerable)",
        "run_config": rows[0].get("run_config", "{}") if rows else "{}",
        "n_answerable": heldout_denominator,
        "n_unanswerable": 0,
        "hit_at_k_numerator": "",
        "hit_at_k_denominator": heldout_denominator,
        "hit_at_k": "",
        "hit_at_k_A": round(heldout_hits_a / float(len(heldout_a)), 4) if heldout_a else "",
        "hit_at_k_B": round(heldout_hits_b / float(len(heldout_b)), 4) if heldout_b else "",
        "hit_at_k_denominator_A": len(heldout_a),
        "hit_at_k_denominator_B": len(heldout_b),
        "answer_accuracy_A_numerator": sum(heldout_labels_a),
        "answer_accuracy_A_denominator": len(heldout_a),
        "answer_accuracy_A": round(sum(heldout_labels_a) / float(len(heldout_a)), 4) if len(heldout_labels_a) == len(heldout_a) and heldout_a else "PENDING_MANUAL_LABELS",
        "answer_accuracy_B_numerator": sum(heldout_labels_b),
        "answer_accuracy_B_denominator": len(heldout_b),
        "answer_accuracy_B": round(sum(heldout_labels_b) / float(len(heldout_b)), 4) if len(heldout_labels_b) == len(heldout_b) and heldout_b else "PENDING_MANUAL_LABELS",
        "answer_accuracy_numerator": "",
        "answer_accuracy_denominator": len({row["qid"] for row in heldout}),
        "answer_accuracy": "NOT_REPORTED_SUBSET",
        "manual_correctness_labels": 0,
        "refusal_correct_numerator": 0,
        "refusal_correct_denominator": 0,
        "refusal_rate": "",
        "citation_valid_numerator": "",
        "citation_valid_denominator": "",
        "citation_valid_rate": "",
        "error_count": sum(1 for row in heldout if row["status"] == "error" or row.get("run_error")),
        "unanswerable_error_count": 0,
        "error_qids": json.dumps([{"qid": row.get("qid"), "strategy": row.get("strategy"),
                                    "error_code": row.get("error_code", ""),
                                    "run_error": row.get("run_error", "")} for row in heldout
                                   if row["status"] == "error" or row.get("run_error")], ensure_ascii=False),
    })
    summary_fields = list(dict.fromkeys(key for summary in summaries for key in summary))
    with summary_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summaries)
    return per_question, summary_path


def _load_real_runtime(config_path: Path, retry_limit_override: Optional[int] = None) -> Tuple[Mapping[str, Any], Any, Callable[..., Any], Callable[..., Any], int]:
    try:
        import yaml
        from src.generate import answer
        from src.m2_adapter import create_backend
        from src.retrieval import retrieve
    except ImportError as exc:
        raise DatasetError("integrated M2/M3/M4 modules or PyYAML are unavailable: {}".format(exc)) from exc
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    except (OSError, Exception) as exc:
        raise DatasetError("cannot load {}: {}".format(config_path, exc)) from exc
    if not isinstance(config, Mapping):
        raise DatasetError("{} must contain a YAML mapping".format(config_path))
    retrieval_config = config.get("retrieval", {}) or {}
    generation_config = config.get("generation", {}) or {}
    if not isinstance(retrieval_config, Mapping) or not isinstance(generation_config, Mapping):
        raise DatasetError("retrieval and generation config sections must be mappings")

    top_k = retrieval_config.get("top_k", 5)
    if type(top_k) is not int or top_k < 1:
        raise DatasetError("retrieval.top_k must be a positive integer")

    configured_retry = generation_config.get("retry_limit", 2)
    retry_limit = configured_retry if retry_limit_override is None else retry_limit_override
    if type(retry_limit) is not int or retry_limit not in (0, 1, 2):
        raise DatasetError("generation.retry_limit must be 0, 1 or 2")

    max_tokens = generation_config.get("max_tokens", 512)
    if type(max_tokens) is not int or max_tokens < 1:
        raise DatasetError("generation.max_tokens must be a positive integer")
    temperature = generation_config.get("temperature", 0)
    if (isinstance(temperature, bool) or not isinstance(temperature, Real)
            or not math.isfinite(float(temperature))):
        raise DatasetError("generation.temperature must be a finite number")
    provider = generation_config.get("provider")
    if provider is not None and (not isinstance(provider, str) or not provider.strip()):
        raise DatasetError("generation.provider must be a nonempty string or null")

    # Validate all configuration before opening the vector-store backend.
    backend = create_backend(config)

    def do_retrieve(question: Mapping[str, Any], stream: str, k: int) -> List[Dict[str, Any]]:
        return retrieve(str(question["question"]), stream=stream, top_k=k,
                        backend=backend, config=config)

    def to_m4(question: str, chunks: List[Dict[str, str]]) -> Mapping[str, Any]:
        return answer(
            question, chunks, retry_limit=retry_limit, provider=provider,
            max_tokens=max_tokens, temperature=temperature,
        )

    return config, backend, do_retrieve, to_m4, retry_limit


def run_real(
    questions_path: Path,
    chunks_a_path: Path,
    chunks_b_path: Path,
    config_path: Path,
    *,
    top_k: Optional[int] = None,
    strategies: Sequence[str] = ("A", "B"),
    estimate_only: bool = False,
    approved_max_llm_calls: Optional[int] = None,
    output_dir: Path = Path("results"),
    manual_scores_path: Optional[Path] = None,
    min_answerable: int = 20,
    min_unanswerable: int = 5,
    retry_limit: Optional[int] = None,
) -> int:
    if not isinstance(strategies, (list, tuple)) or not strategies:
        raise DatasetError("strategies must be a nonempty list containing A and/or B")
    if any(strategy not in ("A", "B") for strategy in strategies) or len(set(strategies)) != len(strategies):
        raise DatasetError("strategies must contain unique values from A and B")
    if type(min_answerable) is not int or min_answerable < 0:
        raise DatasetError("min_answerable must be a non-negative integer")
    if type(min_unanswerable) is not int or min_unanswerable < 0:
        raise DatasetError("min_unanswerable must be a non-negative integer")
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise DatasetError("top_k must be a positive integer")
    if approved_max_llm_calls is not None and (
        type(approved_max_llm_calls) is not int or approved_max_llm_calls < 0
    ):
        raise DatasetError("approved_max_llm_calls must be a non-negative integer")
    questions = read_jsonl(questions_path)
    indexes = {
        "A": load_chunk_index(chunks_a_path, "A"),
        "B": load_chunk_index(chunks_b_path, "B"),
    }
    validation = validate_questions(
        questions, indexes["A"], indexes["B"],
        min_answerable=min_answerable, min_unanswerable=min_unanswerable,
    )
    if not validation["ok"]:
        for error in validation["errors"]:
            print("DATASET ERROR: {}".format(error), file=sys.stderr)
        return 2
    config, backend, retrieve_fn, answer_fn, effective_retry_limit = _load_real_runtime(config_path, retry_limit)
    chosen_top_k = (config.get("retrieval", {}) or {}).get("top_k", 5) if top_k is None else top_k
    if type(chosen_top_k) is not int or chosen_top_k < 1:
        close = getattr(backend, "close", None)
        if callable(close): close()
        raise DatasetError("top_k must be a positive integer")
    run_config = {
        "config_path": str(config_path), "top_k": chosen_top_k, "strategy": list(strategies),
        "embedding_provider": (config.get("embedding", {}) or {}).get("provider"),
        "embedding_model": (config.get("embedding", {}) or {}).get("model"),
        "embedding_version": (config.get("embedding", {}) or {}).get("version"),
        "rerank_method": (config.get("retrieval", {}) or {}).get("rerank_method"),
        "semantic_weight": (config.get("retrieval", {}) or {}).get("semantic_weight"),
        "location_weight": (config.get("retrieval", {}) or {}).get("location_weight"),
        "generation_provider": (config.get("generation", {}) or {}).get("provider"),
        "generation_model": (config.get("generation", {}) or {}).get("model"),
        "generation_prompt_version": (config.get("generation", {}) or {}).get("prompt_version"),
        "generation_max_tokens": (config.get("generation", {}) or {}).get("max_tokens"),
        "generation_temperature_setting": (config.get("generation", {}) or {}).get("temperature"),
        "generation_temperature_sent": str((config.get("generation", {}) or {}).get("provider", "")).lower() != "deepseek",
        "generation_thinking": (config.get("generation", {}) or {}).get("thinking"),
        "generation_response_format": (config.get("generation", {}) or {}).get("response_format"),
        "retry_limit": effective_retry_limit,
    }

    # Retrieval is completed first. No M4 call occurs during this phase.
    retrieved: Dict[Tuple[str, str], Tuple[List[Dict[str, Any]], str]] = {}
    for question in questions:
        for stream in strategies:
            try:
                hits = retrieve_fn(question, stream, chosen_top_k)
                retrieved[(question["qid"], stream)] = (hits, "")
            except Exception as exc:
                retrieved[(question["qid"], stream)] = ([], "{}: {}".format(type(exc).__name__, exc))
    nonempty = sum(bool(hits) for hits, error in retrieved.values() if not error)
    max_calls = nonempty * (effective_retry_limit + 1)
    print("Real retrieval estimate: {} question/stream inputs with evidence.".format(nonempty))
    print("M4 retry_limit: {}; maximum possible live API requests: {}.".format(effective_retry_limit, max_calls))
    if estimate_only:
        close = getattr(backend, "close", None)
        if callable(close):
            close()
        print("Estimate only: no M4 answer() calls were made.")
        return 0
    if max_calls and approved_max_llm_calls != max_calls:
        close = getattr(backend, "close", None)
        if callable(close):
            close()
        print("STOP: pass --approved-max-llm-calls {} only after user approval; no M4 calls were made.".format(max_calls), file=sys.stderr)
        return 3

    def replay_retrieve(question: Mapping[str, Any], stream: str, k: int) -> List[Dict[str, Any]]:
        return retrieved[(question["qid"], stream)][0]

    def guarded_answer(question_text: str, generation_chunks: List[Dict[str, str]]) -> Mapping[str, Any]:
        # Empty evidence is a local refusal in M4 and does not issue an API request.
        return answer_fn(question_text, generation_chunks)

    # Attach retrieval errors to outputs while retaining them in denominators.
    rows = _run_rows(questions, indexes, replay_retrieve, guarded_answer,
                     validation["mappings"], top_k=chosen_top_k,
                     mode="real", strategies=strategies, run_config=run_config,
                     manual_scores=_read_scores(manual_scores_path))
    for row in rows:
        error = retrieved[(row["qid"], row["stream"])][1]
        if error:
            row["run_error"] = error
            row["status"] = "error"
            row["answer"] = ""
            row["hit_at_k"] = 0 if row["answerable"] else ""
            row["refusal_correct"] = 0 if not row["answerable"] else ""
    files = _write_outputs(rows, output_dir, "real")
    close = getattr(backend, "close", None)
    if callable(close):
        close()
    print("Wrote {} and {}".format(*files))
    print("Run output is a real model run requiring human correctness/citation review.")
    return 0


def yaml_safe_config(path: Path) -> Mapping[str, Any]:
    import yaml
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    return config if isinstance(config, Mapping) else {}


def run_mock(output_dir: Path) -> Tuple[Path, Path]:
    questions, indexes = _mock_fixture()
    validation = validate_questions(questions, indexes["A"], indexes["B"], min_answerable=1)
    if not validation["ok"]:
        raise DatasetError("internal mock fixture invalid: {}".format("; ".join(validation["errors"])))
    rows = _run_rows(questions, indexes, _mock_retrieve, _mock_answer,
                     validation["mappings"], top_k=5, mode="synthetic_mock")
    return _write_outputs(rows, output_dir, "synthetic_mock")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="M5: evaluate A/B retrieval and grounded answers.")
    parser.add_argument("--mode", choices=("mock", "real"), default="mock")
    parser.add_argument("--questions", default="data/eval/qa.jsonl")
    parser.add_argument("--chunks-a", default="data/chunks/A.jsonl")
    parser.add_argument("--chunks-b", default="data/chunks/B.jsonl")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--strategy", choices=("A", "B", "both"), default="both")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-answerable", type=int, default=20)
    parser.add_argument("--min-unanswerable", type=int, default=5)
    parser.add_argument("--estimate-only", action="store_true",
                        help="run retrieval only and estimate maximum LLM requests; never call M4")
    parser.add_argument("--approved-max-llm-calls", type=int, default=None,
                        help="explicitly approved upper bound; M4 is blocked if the estimate differs")
    parser.add_argument("--retry-limit", type=int, choices=(0, 1, 2), default=None,
                        help="override config generation.retry_limit; default is the frozen config value")
    parser.add_argument("--manual-scores", default=None,
                        help="optional CSV with qid,stream,correct columns (human labels only)")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)
    try:
        if args.mode == "mock":
            files = run_mock(Path(args.output_dir or "results/mock"))
            print("SYNTHETIC MOCK ONLY; do not report these values as project results.")
            print("Wrote {} and {}".format(*files))
            return 0
        strategies = ("A", "B") if args.strategy == "both" else (args.strategy,)
        return run_real(
            Path(args.questions), Path(args.chunks_a), Path(args.chunks_b), Path(args.config),
            top_k=args.top_k, strategies=strategies, estimate_only=args.estimate_only,
            approved_max_llm_calls=args.approved_max_llm_calls,
            output_dir=Path(args.output_dir or "results"),
            manual_scores_path=Path(args.manual_scores) if args.manual_scores else None,
            min_answerable=args.min_answerable,
            min_unanswerable=args.min_unanswerable,
            retry_limit=args.retry_limit,
        )
    except (DatasetError, ValueError, OSError) as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
