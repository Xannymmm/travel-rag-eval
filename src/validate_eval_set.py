"""Validate the M5 question set and map evidence to both chunking streams.

This module performs structural and textual-anchor checks. A successful mapping
does not establish that the cited chunk semantically supports the reference answer;
that remains a human review step.

Recommended invocation from the repository root::

    python -m src.validate_eval_set \
      --questions data/eval/qa.jsonl \
      --chunks-a data/chunks/A.jsonl --chunks-b data/chunks/B.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


class DatasetError(ValueError):
    """Raised for malformed evaluation or chunk JSONL input."""


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise DatasetError("cannot read {}: {}".format(path, exc)) from exc
    for line_no, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise DatasetError("{}:{}: invalid JSON: {}".format(path, line_no, exc)) from exc
        if not isinstance(item, dict):
            raise DatasetError("{}:{}: each JSONL line must be an object".format(path, line_no))
        item["__line__"] = line_no
        records.append(item)
    return records


def _tokens(text: str) -> List[str]:
    return re.findall(r"[\w]+", text.casefold(), flags=re.UNICODE)


def evidence_coverage(evidence_text: str, chunk_text: str) -> float:
    """Return token recall of an evidence anchor in one chunk (0.0 to 1.0)."""
    wanted = _tokens(evidence_text)
    available = Counter(_tokens(chunk_text))
    if not wanted:
        return 0.0
    remaining = available.copy()
    matched = 0
    for token in wanted:
        if remaining[token] > 0:
            matched += 1
            remaining[token] -= 1
    return matched / float(len(wanted))


def load_chunk_index(path: Path, strategy: str) -> Dict[str, Dict[str, Any]]:
    required = ("chunk_id", "doc_id", "text", "source", "location", "strategy_id")
    records = read_jsonl(path)
    index: Dict[str, Dict[str, Any]] = {}
    for item in records:
        missing = [key for key in required if not isinstance(item.get(key), str) or not item[key].strip()]
        if missing:
            raise DatasetError("{}:{}: missing/empty required chunk fields: {}".format(
                path, item.get("__line__"), ", ".join(missing)))
        chunk_id = item["chunk_id"]
        if chunk_id in index:
            raise DatasetError("{}:{}: duplicate chunk_id {!r}".format(path, item.get("__line__"), chunk_id))
        if item["strategy_id"] != strategy:
            raise DatasetError("{}:{}: expected strategy_id {}, got {!r}".format(
                path, item.get("__line__"), strategy, item["strategy_id"]))
        index[chunk_id] = item
    return index


def _normalize_evidence(question: Mapping[str, Any]) -> List[Dict[str, Any]]:
    raw = question.get("gold_evidence")
    if raw is None and question.get("gold_evidence_text"):
        # Compatibility with M1's candidate-QA shape.
        raw = [{
            "doc_id": question.get("doc_id"),
            "location": question.get("section", ""),
            "text": question.get("gold_evidence_text"),
        }]
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, dict)]


def _explicit_ids(question: Mapping[str, Any], evidence: Mapping[str, Any], strategy: str) -> List[str]:
    plural = "chunk_ids_{}".format(strategy)
    singular = "chunk_id_{}".format(strategy)
    value = evidence.get(plural, evidence.get(singular))
    if value is None:
        value = question.get(plural, question.get(singular))
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(v, str) and v.strip() for v in value):
        return value
    return []


def map_evidence(
    question: Mapping[str, Any],
    evidence: Sequence[Mapping[str, Any]],
    index: Mapping[str, Mapping[str, Any]],
    strategy: str,
    minimum_coverage: float = 0.80,
) -> Tuple[List[str], List[str]]:
    """Map evidence to chunk IDs; return (IDs, validation errors).

    Explicit A/B IDs are structurally checked against chunk and document IDs.
    If absent, a quote must have at least ``minimum_coverage`` token recall in
    one or more same-document chunks. This is only a locator check, not entailment.
    """
    mapped: List[str] = []
    errors: List[str] = []
    for evidence_no, item in enumerate(evidence, 1):
        doc_id = item.get("doc_id", question.get("doc_id"))
        quote = item.get("text", item.get("quote", ""))
        ids = _explicit_ids(question, item, strategy)
        if ids:
            for chunk_id in ids:
                record = index.get(chunk_id)
                if record is None:
                    errors.append("evidence #{}: {} chunk {!r} not found".format(evidence_no, strategy, chunk_id))
                elif doc_id and record.get("doc_id") != doc_id:
                    errors.append("evidence #{}: chunk {!r} belongs to {}, expected {}".format(
                        evidence_no, chunk_id, record.get("doc_id"), doc_id))
                else:
                    mapped.append(chunk_id)
            continue
        if not isinstance(doc_id, str) or not doc_id.strip():
            errors.append("evidence #{}: doc_id is required for automatic mapping".format(evidence_no))
            continue
        if not isinstance(quote, str) or not quote.strip():
            errors.append("evidence #{}: provide text/quote or explicit {} chunk IDs".format(evidence_no, strategy))
            continue
        candidates = [record for record in index.values() if record.get("doc_id") == doc_id]
        matches = [record for record in candidates if evidence_coverage(quote, str(record.get("text", ""))) >= minimum_coverage]
        if not matches:
            best = max((evidence_coverage(quote, str(record.get("text", ""))) for record in candidates), default=0.0)
            errors.append("evidence #{}: no {} chunk in {} reaches {:.0%} quote-token coverage (best {:.0%})".format(
                evidence_no, strategy, doc_id, minimum_coverage, best))
            continue
        mapped.extend(record["chunk_id"] for record in matches)
    return sorted(set(mapped)), errors


def validate_questions(
    questions: Sequence[Mapping[str, Any]],
    chunks_a: Mapping[str, Mapping[str, Any]],
    chunks_b: Mapping[str, Mapping[str, Any]],
    min_answerable: int = 20,
    min_unanswerable: int = 0,
    minimum_coverage: float = 0.80,
) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    seen: set = set()
    answerable = 0
    unanswerable = 0
    mappings: Dict[str, Dict[str, List[str]]] = {}

    for row_no, question in enumerate(questions, 1):
        qid = question.get("qid")
        if not isinstance(qid, str) or not qid.strip():
            errors.append("question #{}: qid is required".format(row_no))
            continue
        if qid in seen:
            errors.append("{}: duplicate qid".format(qid))
        seen.add(qid)
        if not isinstance(question.get("question"), str) or not question["question"].strip():
            errors.append("{}: question must be a nonempty string".format(qid))
        answerable_value = question.get("answerable")
        if not isinstance(answerable_value, bool):
            errors.append("{}: answerable must be true or false".format(qid))
            continue
        evidence = _normalize_evidence(question)
        if answerable_value:
            answerable += 1
            if not isinstance(question.get("reference_answer"), str) or not question["reference_answer"].strip():
                errors.append("{}: answerable question needs reference_answer".format(qid))
            if not evidence:
                errors.append("{}: answerable question needs nonempty gold_evidence".format(qid))
            else:
                mappings[qid] = {}
                for strategy, index in (("A", chunks_a), ("B", chunks_b)):
                    ids, map_errors = map_evidence(question, evidence, index, strategy, minimum_coverage)
                    mappings[qid][strategy] = ids
                    errors.extend("{}: {}".format(qid, error) for error in map_errors)
                    if not ids and not map_errors:
                        errors.append("{}: no gold chunks mapped for strategy {}".format(qid, strategy))
        else:
            unanswerable += 1
            if evidence:
                errors.append("{}: unanswerable questions must have empty/missing gold_evidence".format(qid))

    if answerable < min_answerable:
        errors.append("only {} answerable questions; minimum is {}".format(answerable, min_answerable))
    if unanswerable < min_unanswerable:
        errors.append("only {} unanswerable questions; minimum requested is {}".format(unanswerable, min_unanswerable))
    if unanswerable == 0:
        warnings.append("no unanswerable questions supplied; this is permitted unless the team requires them")
    return {
        "ok": not errors,
        "n_questions": len(questions),
        "n_answerable": answerable,
        "n_unanswerable": unanswerable,
        "mappings": mappings,
        "errors": errors,
        "warnings": warnings,
        "mapping_note": "Structural/text-anchor mapping only; human semantic review is still required.",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate M5 QA evidence and A/B chunk mappings.")
    parser.add_argument("--questions", default="data/eval/qa.jsonl")
    parser.add_argument("--chunks-a", default="data/chunks/A.jsonl")
    parser.add_argument("--chunks-b", default="data/chunks/B.jsonl")
    parser.add_argument("--min-answerable", type=int, default=20)
    parser.add_argument("--min-unanswerable", type=int, default=5)
    parser.add_argument("--minimum-coverage", type=float, default=0.80)
    args = parser.parse_args(argv)
    try:
        questions = read_jsonl(Path(args.questions))
        chunks_a = load_chunk_index(Path(args.chunks_a), "A")
        chunks_b = load_chunk_index(Path(args.chunks_b), "B")
        result = validate_questions(questions, chunks_a, chunks_b, args.min_answerable,
                                    args.min_unanswerable, args.minimum_coverage)
    except DatasetError as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 2
    print("Questions: {} (answerable {}, unanswerable {})".format(
        result["n_questions"], result["n_answerable"], result["n_unanswerable"]))
    print(result["mapping_note"])
    for warning in result["warnings"]:
        print("WARNING: {}".format(warning))
    for error in result["errors"]:
        print("ERROR: {}".format(error))
    if result["ok"]:
        print("RESULT: PASS")
        return 0
    print("RESULT: FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
