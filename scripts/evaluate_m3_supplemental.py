#!/usr/bin/env python3
"""Additional *source-anchored* M3 diagnostics on the exact official M1 indexes.

These 20 independently authored questions are not M1's four tuning questions
and have NOT been reviewed by M5. Their evidence quotes are mapped to M1's
unchanged A/B chunk IDs BEFORE retrieval, never inferred from search hits.

This script reuses the fully built production FastEmbed/SQLite indexes and
frozen retrieval configuration; it does not rebuild, change the reranker, or
claim that authored relevance labels are official M5 judgments.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.retrieval import RetrievalConfig, load_backend, retrieve, to_generation_chunks
from scripts.run_m3_official_m1 import hit_metrics, load_jsonl, mean, sha256_file, write_jsonl

REQUIRED = {"qid", "doc_id", "question", "reference_answer", "evidence_quote", "label_status"}
ALLOWED_DOCS = {"DOC01", "DOC02", "DOC03", "DOC04"}
SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


def _normalized(value: str) -> str:
    return " ".join(value.casefold().split())


def map_source_anchored_labels(
    cases: list[dict[str, Any]],
    records_by_strategy: dict[str, dict[str, dict[str, Any]]],
    clean_texts: dict[str, str],
    excluded_qids: set[str],
) -> list[dict[str, Any]]:
    """Map predeclared literal evidence quotes to unchanged, validated M1 IDs."""
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for case in cases:
        missing = REQUIRED - set(case)
        if missing:
            raise ValueError(f"Supplemental QA entry is missing fields: {sorted(missing)}")
        qid = case["qid"]
        if not isinstance(qid, str) or not SAFE_ID.fullmatch(qid):
            raise ValueError(f"Invalid question ID: {qid!r}")
        if qid in seen or qid in excluded_qids:
            raise ValueError(f"Repeated or M1-tuning question ID: {qid}")
        seen.add(qid)
        doc_id = case["doc_id"]
        if doc_id not in ALLOWED_DOCS:
            raise ValueError(f"{qid}: unknown M1 document {doc_id!r}")
        if any(not isinstance(case[field], str) or not case[field].strip()
               for field in ("question", "reference_answer", "evidence_quote")):
            raise ValueError(f"{qid}: required question/answer/evidence text is empty")
        quote = _normalized(case["evidence_quote"])
        if len(quote) < 28:
            raise ValueError(f"{qid}: source anchor is too short to establish provenance")
        if case["label_status"] != "developer_source_anchored_not_M5_reviewed":
            raise ValueError(f"{qid}: label_status must disclose lack of M5 review")
        if quote not in _normalized(clean_texts[doc_id]):
            raise ValueError(f"{qid}: evidence quote is absent from the original M1 cleaned document")
        mapped = {}
        for strategy in ("A", "B"):
            matched = [
                chunk_id
                for chunk_id, item in records_by_strategy[strategy].items()
                if item["doc_id"] == doc_id
                and quote in _normalized(item["text"])
            ]
            if not matched:
                raise ValueError(
                    f"{qid}: no M1 {strategy} chunk contains the declared evidence quote"
                )
            mapped[strategy] = matched
        output.append({**case, "mapped_gold_ids": mapped})
    if not output:
        raise ValueError("Supplemental question file is empty")
    return output


def _summarize(rows: list[dict[str, Any]], question_count: int, settings: RetrievalConfig) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "status": "supplemental_developer_source_anchored_not_M5_gold",
        "source": "official_M1_four_document_A_B_indexes",
        "questions": question_count,
        "queries": len(rows),
        "top_k": 5,
        "candidate_k": settings.candidate_k,
        "rerank_method": settings.rerank_method,
        "semantic_weight": settings.semantic_weight,
        "location_weight": settings.location_weight,
        "streams": {},
    }
    for stream in ("A", "B"):
        items = [item for item in rows if item["stream"] == stream]
        summary["streams"][stream] = {
            "questions": len(items),
            "baseline_hit_at_k": {
                str(k): mean([float(item["baseline"]["hit_at_k"][str(k)]) for item in items])
                for k in (1, 3, 5)
            },
            "hybrid_hit_at_k": {
                str(k): mean([float(item["hybrid"]["hit_at_k"][str(k)]) for item in items])
                for k in (1, 3, 5)
            },
            "baseline_gold_recall_at_5": mean([item["baseline"]["gold_recall_at_k"]["5"] for item in items]),
            "hybrid_gold_recall_at_5": mean([item["hybrid"]["gold_recall_at_k"]["5"] for item in items]),
            "baseline_mrr_at_5": mean([item["baseline"]["reciprocal_rank_at_5"] for item in items]),
            "hybrid_mrr_at_5": mean([item["hybrid"]["reciprocal_rank_at_5"] for item in items]),
            "candidate_recall_at_100": mean([float(item["candidate_pool"]["hit_at_100"]) for item in items]),
            "baseline_mean_latency_ms": mean([item["baseline"]["latency_ms"] for item in items]),
            "hybrid_mean_latency_ms": mean([item["hybrid"]["latency_ms"] for item in items]),
            "by_document": {
                doc_id: {
                    "questions": len([item for item in items if item["doc_id"] == doc_id]),
                    "baseline_hit_at_5": mean([
                        float(item["baseline"]["hit_at_k"]["5"])
                        for item in items if item["doc_id"] == doc_id
                    ]),
                    "hybrid_hit_at_5": mean([
                        float(item["hybrid"]["hit_at_k"]["5"])
                        for item in items if item["doc_id"] == doc_id
                    ]),
                }
                for doc_id in sorted(ALLOWED_DOCS)
            },
            "per_question": [{
                "qid": item["qid"],
                "baseline_first_gold_rank": item["baseline"]["first_gold_rank"],
                "hybrid_first_gold_rank": item["hybrid"]["first_gold_rank"],
                "baseline_hit_at_5": item["baseline"]["hit_at_k"]["5"],
                "hybrid_hit_at_5": item["hybrid"]["hit_at_k"]["5"],
            } for item in items],
        }
    return summary


def run(run_dir: Path, questions_path: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    questions_path = questions_path.resolve()
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Official M1 run manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("data_status") != "official_m1_committed_corpus":
        raise RuntimeError("Refusing to evaluate a non-official M1 experiment")
    if manifest["vector_store"]["m2_verification"]["failed"] != 0:
        raise RuntimeError("M2 index verification was not successful")
    if manifest["vector_store"]["index_manifest"].get("demo"):
        raise RuntimeError("Refusing M2 synthetic/demo index")

    config_path = run_dir / "resolved_config.yaml"
    cfg = load_config(config_path)
    if cfg.get("embedding.provider") != "fastembed":
        raise RuntimeError("Supplemental evaluation requires real FastEmbed, not HashEmbedder")
    if cfg.fingerprint() != manifest["vector_store"]["config_fingerprint"]:
        raise RuntimeError("Resolved config fingerprint changed since the M2 index build")
    root = cfg.path("vector_store.root")
    if not (root / "kb_A.sqlite3").is_file() or not (root / "kb_B.sqlite3").is_file():
        raise FileNotFoundError("Original M1-backed A/B SQLite index is missing")
    if sha256_file(config_path) != manifest["resolved_config"]["sha256"]:
        raise RuntimeError("Resolved retrieval config has changed after the original run")

    records = {
        strategy: {
            item["chunk_id"]: item
            for item in load_jsonl(run_dir / "data/chunks" / f"{strategy}.jsonl")
        }
        for strategy in ("A", "B")
    }
    for strategy, expected in (("A", 506), ("B", 225)):
        if len(records[strategy]) != expected:
            raise RuntimeError(f"M1 {strategy} chunk count unexpectedly changed")
        source_hash = sha256_file(run_dir / "data/chunks" / f"{strategy}.jsonl")
        if source_hash != manifest["m1"]["data_validation"]["strategies"][strategy]["source_sha256"]:
            raise RuntimeError(f"M1 {strategy} JSONL bytes no longer match the validated snapshot")

    cases = load_jsonl(questions_path)
    m1_tuning_cases = load_jsonl(run_dir / "data/eval/m1_candidate_qa_mapped.jsonl")
    clean_texts = {
        doc_id: (run_dir / "data/clean" / f"{doc_id}.txt").read_text(encoding="utf-8")
        for doc_id in sorted(ALLOWED_DOCS)
    }
    mapped = map_source_anchored_labels(
        cases, records, clean_texts, {case["qid"] for case in m1_tuning_cases}
    )

    settings = RetrievalConfig.from_mapping(cfg.as_dict())
    if (settings.rerank_method != "hybrid_bm25" or settings.candidate_k != 100
            or settings.semantic_weight != 0.55 or settings.location_weight != 8.0):
        raise RuntimeError("Frozen M3 hybrid parameters changed after M1 development-set tuning")
    baseline_data = copy.deepcopy(cfg.as_dict())
    baseline_data["retrieval"]["rerank_method"] = "none"
    baseline_data["retrieval"].pop("candidate_k", None)
    baseline_settings = RetrievalConfig.from_mapping(baseline_data)

    rows = []
    handoff = []
    backend = load_backend("src.m2_adapter:create_backend", cfg.as_dict())
    try:
        if set(backend.strategies()) != {"A", "B"}:
            raise RuntimeError("M2 backend did not expose both official M1 strategies")
        for case in mapped:
            for strategy in ("A", "B"):
                question = case["question"]
                gold_ids = case["mapped_gold_ids"][strategy]
                start = time.perf_counter()
                baseline = retrieve(question, strategy, top_k=5, backend=backend, config=baseline_settings)
                baseline_time = round((time.perf_counter() - start) * 1000, 3)
                start = time.perf_counter()
                hybrid = retrieve(question, strategy, top_k=5, backend=backend, config=settings)
                hybrid_time = round((time.perf_counter() - start) * 1000, 3)
                start = time.perf_counter()
                candidates = retrieve(question, strategy, top_k=100, backend=backend, config=baseline_settings)
                candidate_time = round((time.perf_counter() - start) * 1000, 3)
                result = {
                    "qid": case["qid"],
                    "doc_id": case["doc_id"],
                    "question": question,
                    "reference_answer": case["reference_answer"],
                    "evidence_quote": case["evidence_quote"],
                    "label_status": case["label_status"],
                    "stream": strategy,
                    "gold_chunk_ids": gold_ids,
                    "baseline": {"latency_ms": baseline_time, **hit_metrics(baseline, gold_ids), "results": baseline},
                    "candidate_pool": {
                        "k": 100, "latency_ms": candidate_time,
                        "hit_at_100": int(bool(set(gold_ids) & {hit["chunk_id"] for hit in candidates})),
                    },
                    "hybrid": {
                        "latency_ms": hybrid_time, **hit_metrics(hybrid, gold_ids),
                        "results": hybrid,
                    },
                }
                rows.append(result)
                handoff.append({
                    "qid": case["qid"], "stream": strategy,
                    "question": question, "retrieved_chunks": to_generation_chunks(hybrid),
                    "source_m1_commit": manifest["m1"]["commit"],
                    "label_status": case["label_status"],
                })
    finally:
        backend.close()

    summary = _summarize(rows, len(mapped), settings)
    write_jsonl(run_dir / "supplemental_qa_mapped.jsonl", mapped)
    write_jsonl(run_dir / "supplemental_retrieval_results.jsonl", rows)
    write_jsonl(run_dir / "supplemental_m4_handoff.jsonl", handoff)
    summary["provenance"] = {
        "m1_commit": manifest["m1"]["commit"],
        "m1_chunk_sha256": {
            strategy: manifest["m1"]["data_validation"]["strategies"][strategy]["source_sha256"]
            for strategy in ("A", "B")
        },
        "resolved_config_sha256": sha256_file(config_path),
        "supplemental_questions_sha256": sha256_file(questions_path),
    }
    summary["limitations"] = [
        "Questions were newly authored from M1 article evidence, not blindly sampled from users.",
        "Question evidence anchors match unchanged M1 clean text and A/B chunks, but relevance labels have NOT been independently reviewed by M5.",
        "This diagnostic set was not used to tune any retrieval parameter in this run.",
        "Exact-string source anchors can miss semantically relevant alternative chunks and may underestimate recall.",
        "Scores do not establish M4 generated-answer quality, citation support, or abstention.",
    ]
    (run_dir / "supplemental_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate frozen M3 on new source-anchored M1-corpus questions")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--questions", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        run(args.run_dir, args.questions)
        return 0
    except Exception as exc:
        print(f"SUPPLEMENTAL REAL-DATA EVALUATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
