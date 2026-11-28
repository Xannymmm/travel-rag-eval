#!/usr/bin/env python3
"""Build and evaluate M3 using the exact, committed M1 A/B datasets.

This runner does not re-clean or re-chunk M1's data. It validates the committed
JSONL against M1's cleaned sources and manifest, copies the original bytes into
an isolated run directory, builds M2's real FastEmbed/SQLite indexes, and
retrieves against M1's own chunk-level gold mappings.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import re
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config, load_config
from src.embed_index import build, verify
from src.embeddings import build_embedder
from src.retrieval import RetrievalConfig, load_backend, retrieve, to_generation_chunks

ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
STRATEGIES = {"A": 800, "B": 1600}
EXPECTED_DOCUMENTS = {"DOC01", "DOC02", "DOC03", "DOC04"}
EXPECTED_COUNTS = {"A": 506, "B": 225}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise RuntimeError(f"{path}:{line_number}: blank JSONL line is not allowed.")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise RuntimeError(f"{path}:{line_number}: each JSONL record must be an object.")
            records.append(record)
    if not records:
        raise RuntimeError(f"{path}: empty JSONL dataset.")
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def validate_m1_dataset(
    m1_root: Path,
    expected_counts: Mapping[str, int] | None = EXPECTED_COUNTS,
) -> dict[str, Any]:
    """Fail closed unless M1 IDs, fields, source hashes, offsets and QA mappings agree."""
    data_root = m1_root / "data"
    chunks_root = data_root / "chunks"
    clean_root = data_root / "clean"
    raw_root = data_root / "raw"
    manifest_path = data_root / "manifest.csv"
    qa_path = data_root / "eval" / "m1_candidate_qa_mapped.jsonl"

    for required_path in (manifest_path, qa_path, chunks_root / "A.jsonl", chunks_root / "B.jsonl"):
        if not required_path.is_file():
            raise FileNotFoundError(f"Required M1 artifact is missing: {required_path}")

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))
    manifest_by_doc = {row["doc_id"]: row for row in manifest_rows}
    if set(manifest_by_doc) != EXPECTED_DOCUMENTS:
        raise RuntimeError(
            f"M1 manifest documents differ from expected four documents: {sorted(manifest_by_doc)}"
        )

    clean_texts: dict[str, str] = {}
    source_metadata: dict[str, dict[str, Any]] = {}
    for doc_id, row in manifest_by_doc.items():
        clean_path = clean_root / f"{doc_id}.txt"
        stats_path = clean_root / f"{doc_id}_clean_stats.json"
        raw_path = raw_root / row["raw_file"]
        metadata_path = raw_root / f"doc{doc_id[-2:]}_metadata.json"
        for path in (clean_path, stats_path, raw_path, metadata_path):
            if not path.is_file():
                raise FileNotFoundError(f"M1 source/provenance file is missing: {path}")

        clean_text = clean_path.read_text(encoding="utf-8")
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        raw_hash = sha256_file(raw_path)
        if raw_hash != row["raw_sha256"]:
            raise RuntimeError(f"{doc_id}: raw HTML SHA-256 does not match data/manifest.csv.")
        if metadata.get("raw_sha256") != raw_hash:
            raise RuntimeError(f"{doc_id}: raw HTML SHA-256 does not match its metadata JSON.")
        if int(row["cleaned_characters"]) != len(clean_text):
            raise RuntimeError(f"{doc_id}: cleaned character count does not match manifest.")
        if int(stats.get("cleaned_characters", -1)) != len(clean_text):
            raise RuntimeError(f"{doc_id}: cleaned character count does not match cleaning stats.")
        if int(metadata.get("revision_id", -1)) != int(row["revision_id"]):
            raise RuntimeError(f"{doc_id}: revision ID differs between manifest and metadata.")
        clean_texts[doc_id] = clean_text
        source_metadata[doc_id] = {
            "title": row["title"],
            "source_url": row["source_url"],
            "revision_id": int(row["revision_id"]),
            "license": row["license"],
            "raw_file": row["raw_file"],
            "raw_sha256": raw_hash,
            "clean_file": f"data/clean/{doc_id}.txt",
            "clean_sha256": sha256_file(clean_path),
            "cleaned_characters": len(clean_text),
        }

    records_by_strategy: dict[str, list[dict[str, Any]]] = {}
    stats_by_strategy: dict[str, dict[str, Any]] = {}
    all_ids: dict[str, set[str]] = {}
    required_fields = {
        "chunk_id", "doc_id", "chunk_index", "text", "source", "location",
        "strategy_id", "start_char", "end_char", "char_count",
    }

    for strategy, target_size in STRATEGIES.items():
        path = chunks_root / f"{strategy}.jsonl"
        records = load_jsonl(path)
        seen: set[str] = set()
        distribution: Counter[str] = Counter()
        lengths: list[int] = []
        offset_errors: list[str] = []
        errors: list[str] = []

        for line_number, item in enumerate(records, 1):
            missing = required_fields - set(item)
            if missing:
                errors.append(f"line {line_number}: missing {sorted(missing)}")
                continue

            chunk_id = item["chunk_id"]
            doc_id = item["doc_id"]
            text_value = item["text"]
            if not isinstance(chunk_id, str) or not ID_PATTERN.fullmatch(chunk_id):
                errors.append(f"line {line_number}: invalid chunk_id {chunk_id!r}")
                continue
            if chunk_id in seen:
                errors.append(f"line {line_number}: duplicate chunk_id {chunk_id}")
                continue
            seen.add(chunk_id)

            if not isinstance(doc_id, str) or doc_id not in manifest_by_doc:
                errors.append(f"{chunk_id}: unknown doc_id {doc_id!r}")
                continue
            if not isinstance(text_value, str) or not text_value.strip():
                errors.append(f"{chunk_id}: empty/non-string text")
                continue
            if not isinstance(item["source"], str) or item["source"] != manifest_by_doc[doc_id]["source_url"]:
                errors.append(f"{chunk_id}: source URL does not match M1 manifest")
            if not isinstance(item["location"], str) or not item["location"].strip():
                errors.append(f"{chunk_id}: missing section/location")
            if item["strategy_id"] != strategy:
                errors.append(f"{chunk_id}: strategy_id {item['strategy_id']!r} != {strategy}")
            if not isinstance(item["chunk_index"], int) or item["chunk_index"] < 0:
                errors.append(f"{chunk_id}: invalid chunk_index")
            elif chunk_id != f"{doc_id}_{strategy}_{item['chunk_index']:04d}":
                errors.append(f"{chunk_id}: ID does not match doc/strategy/chunk_index")

            start, end, declared_count = item["start_char"], item["end_char"], item["char_count"]
            if any(isinstance(value, bool) or not isinstance(value, int) for value in (start, end, declared_count)):
                errors.append(f"{chunk_id}: offsets and char_count must be integers")
                continue
            if start < 0 or end <= start or end > len(clean_texts[doc_id]):
                errors.append(f"{chunk_id}: invalid offsets {start}:{end}")
                continue
            if len(text_value) != declared_count:
                errors.append(f"{chunk_id}: char_count {declared_count} != text length {len(text_value)}")
            if len(text_value) > target_size:
                errors.append(f"{chunk_id}: text length {len(text_value)} exceeds {target_size}")
            if clean_texts[doc_id][start:end].strip() != text_value:
                offset_errors.append(chunk_id)

            distribution[doc_id] += 1
            lengths.append(len(text_value))

        if errors:
            raise RuntimeError(
                f"M1 Strategy {strategy} validation failed ({len(errors)} errors): "
                + "; ".join(errors[:12])
            )
        if offset_errors:
            raise RuntimeError(
                f"M1 Strategy {strategy} has {len(offset_errors)} source-offset mismatches: "
                + ", ".join(offset_errors[:12])
            )
        if set(distribution) != EXPECTED_DOCUMENTS:
            raise RuntimeError(f"M1 Strategy {strategy} does not cover all four documents.")
        if expected_counts is not None and len(records) != expected_counts[strategy]:
            raise RuntimeError(
                f"M1 Strategy {strategy} has {len(records)} chunks; expected {expected_counts[strategy]}."
            )

        records_by_strategy[strategy] = records
        all_ids[strategy] = seen
        stats_by_strategy[strategy] = {
            "chunk_count": len(records),
            "document_distribution": dict(sorted(distribution.items())),
            "average_characters": round(sum(lengths) / len(lengths), 2),
            "minimum_characters": min(lengths),
            "maximum_characters": max(lengths),
            "offset_correspondence_errors": 0,
            "validation_errors": 0,
            "source_file": f"data/chunks/{strategy}.jsonl",
            "source_sha256": sha256_file(path),
        }

    shared_ids = all_ids["A"] & all_ids["B"]
    if shared_ids:
        raise RuntimeError(f"M1 A/B chunk IDs overlap: {sorted(shared_ids)[:10]}")

    qa_cases = load_jsonl(qa_path)
    qids: set[str] = set()
    qa_summary = []
    for case in qa_cases:
        for field in ("qid", "question", "reference_answer", "doc_id", "chunk_id_A", "chunk_id_B"):
            if field not in case:
                raise RuntimeError(f"M1 QA record is missing {field}: {case.get('qid')}")
        qid = case["qid"]
        if qid in qids:
            raise RuntimeError(f"Duplicate M1 QA question ID: {qid}")
        qids.add(qid)
        if case["doc_id"] not in EXPECTED_DOCUMENTS:
            raise RuntimeError(f"{qid}: unknown QA doc_id {case['doc_id']!r}")
        mapping = {}
        for strategy, field in (("A", "chunk_id_A"), ("B", "chunk_id_B")):
            gold_ids = case[field]
            if not isinstance(gold_ids, list) or not gold_ids:
                raise RuntimeError(f"{qid}: {field} must be a non-empty list.")
            lookup = {item["chunk_id"]: item for item in records_by_strategy[strategy]}
            for chunk_id in gold_ids:
                if chunk_id not in lookup:
                    raise RuntimeError(f"{qid}: mapped {strategy} gold chunk not found: {chunk_id}")
                if lookup[chunk_id]["doc_id"] != case["doc_id"]:
                    raise RuntimeError(f"{qid}: mapped chunk {chunk_id} belongs to another document.")
            mapping[strategy] = gold_ids
        qa_summary.append({
            "qid": qid,
            "doc_id": case["doc_id"],
            "gold_chunk_ids": mapping,
        })

    if not qa_cases:
        raise RuntimeError("M1 candidate QA dataset is empty.")

    return {
        "m1_dataset_status": "official_committed_m1_data",
        "documents": source_metadata,
        "strategies": stats_by_strategy,
        "qa": {
            "path": "data/eval/m1_candidate_qa_mapped.jsonl",
            "count": len(qa_cases),
            "mapping_validation": "all mapped IDs exist in the matching strategy and source document",
            "questions": qa_summary,
            "sha256": sha256_file(qa_path),
        },
        "a_b_chunk_ids_disjoint": True,
        "manifest_sha256": sha256_file(manifest_path),
    }


def hit_metrics(hits: list[dict[str, Any]], gold_ids: list[str]) -> dict[str, Any]:
    ranked_ids = [item["chunk_id"] for item in hits]
    relevant_ranks = [rank for rank, chunk_id in enumerate(ranked_ids, 1) if chunk_id in set(gold_ids)]
    first_rank = min(relevant_ranks) if relevant_ranks else None
    return {
        "hit_at_k": {str(k): int(any(chunk_id in set(gold_ids) for chunk_id in ranked_ids[:k]))
                     for k in (1, 3, 5)},
        "gold_recall_at_k": {
            str(k): round(
                len(set(ranked_ids[:k]) & set(gold_ids)) / len(set(gold_ids)), 6
            )
            for k in (1, 3, 5)
        },
        "all_gold_at_k": {
            str(k): int(set(gold_ids) <= set(ranked_ids[:k]))
            for k in (1, 3, 5)
        },
        "gold_count": len(set(gold_ids)),
        "first_gold_rank": first_rank,
        "reciprocal_rank_at_5": round(1 / first_rank, 6) if first_rank else 0.0,
        "retrieved_gold_chunk_ids": [ranked_ids[rank - 1] for rank in relevant_ranks],
    }


def mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def run(args: argparse.Namespace) -> dict[str, Any]:
    m1_root = args.m1_root.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"{output_dir} is not empty. Choose a new output directory to preserve prior evidence."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    m1_validation = validate_m1_dataset(m1_root)
    snapshot_root = output_dir / "data"
    shutil.copytree(m1_root / "data", snapshot_root)
    docs_root = output_dir / "docs"
    docs_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(m1_root / "docs" / "data_notes.md", docs_root / "m1_data_notes.md")

    # Verify the artifact snapshot is byte-identical to the M1 files validated above.
    for strategy in STRATEGIES:
        source = m1_root / "data" / "chunks" / f"{strategy}.jsonl"
        copied = snapshot_root / "chunks" / f"{strategy}.jsonl"
        if sha256_file(source) != sha256_file(copied):
            raise RuntimeError(f"Copied M1 Strategy {strategy} file changed during snapshot.")

    m1_qa = load_jsonl(snapshot_root / "eval" / "m1_candidate_qa_mapped.jsonl")
    config_data = copy.deepcopy(load_config(ROOT / "config.yaml").as_dict())
    provider = config_data.get("embedding", {}).get("provider")
    if provider != "fastembed":
        raise RuntimeError(
            f"Official M1 run requires the configured real FastEmbed provider, got {provider!r}."
        )
    config_data["corpus"]["chunks_dir"] = str(snapshot_root / "chunks")
    config_data["corpus"]["topic"] = "Hong Kong tourism: official M1 four-document corpus"
    config_data["corpus"]["version"] = f"m1-data-{args.m1_commit or 'commit-unrecorded'}"
    config_data["corpus"]["language"] = "en"
    config_data["corpus"]["min_chunk_chars"] = 20
    config_data["embedding"]["cache_dir"] = str(Path.home() / ".cache" / "fastembed")
    config_data["vector_store"]["root"] = str(output_dir / "artifacts" / "vector_db")
    config_data["index"]["cache_dir"] = str(output_dir / "artifacts" / "cache")
    config_data["index"]["log_dir"] = str(output_dir / "artifacts" / "logs")
    cfg = Config.from_dict(config_data, ROOT)
    resolved_config_path = output_dir / "resolved_config.yaml"
    resolved_config_path.write_text(
        yaml.safe_dump(config_data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    embedder = build_embedder(cfg)
    if embedder.dim != 384:
        raise RuntimeError(f"Configured FastEmbed model dimension changed unexpectedly: {embedder.dim}")
    index_manifest = build(
        cfg,
        strategies=["A", "B"],
        chunks_dir=snapshot_root / "chunks",
        strict=True,
        demo=False,
        embedder=embedder,
    )
    for strategy, expected in m1_validation["strategies"].items():
        entry = index_manifest["strategies"].get(strategy, {})
        if entry.get("n_chunks") != expected["chunk_count"]:
            raise RuntimeError(
                f"M2 stored {entry.get('n_chunks')} {strategy} chunks; "
                f"M1 supplied {expected['chunk_count']}."
            )
        if entry.get("n_rejected") != 0 or entry.get("n_failed") != 0:
            raise RuntimeError(f"M2 rejected or failed to embed M1 {strategy} chunks: {entry}")

    verification = verify(
        cfg,
        strategies=["A", "B"],
        sample=10,
        embedder=embedder,
        chunks_dir=snapshot_root / "chunks",
    )
    failed = [item for item in verification if not item["ok"]]
    if failed:
        raise RuntimeError("M2 verification failed: " + json.dumps(failed, ensure_ascii=False))
    (output_dir / "m1_validation.json").write_text(
        json.dumps(m1_validation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "m2_verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    hybrid_settings = RetrievalConfig.from_mapping(cfg.as_dict())
    baseline_config = copy.deepcopy(cfg.as_dict())
    baseline_config["retrieval"]["rerank_method"] = "none"
    baseline_config["retrieval"].pop("candidate_k", None)
    baseline_settings = RetrievalConfig.from_mapping(baseline_config)
    backend = load_backend("src.m2_adapter:create_backend", cfg.as_dict())
    if set(backend.strategies()) != {"A", "B"}:
        actual = backend.strategies()
        backend.close()
        raise RuntimeError(f"M2 adapter exposed unexpected strategies: {actual}")

    records_by_strategy = {
        strategy: {item["chunk_id"]: item for item in records}
        for strategy, records in (
            ("A", load_jsonl(snapshot_root / "chunks" / "A.jsonl")),
            ("B", load_jsonl(snapshot_root / "chunks" / "B.jsonl")),
        )
    }
    retrieval_results = []
    handoff_records = []
    try:
        for case in m1_qa:
            for strategy, gold_field in (("A", "chunk_id_A"), ("B", "chunk_id_B")):
                gold_ids = case[gold_field]
                baseline_started = time.perf_counter()
                baseline_hits = retrieve(
                    case["question"], strategy, top_k=args.top_k,
                    backend=backend, config=baseline_settings,
                )
                baseline_latency = round((time.perf_counter() - baseline_started) * 1000, 3)

                hybrid_started = time.perf_counter()
                hybrid_hits = retrieve(
                    case["question"], strategy, top_k=args.top_k,
                    backend=backend, config=hybrid_settings,
                )
                hybrid_latency = round((time.perf_counter() - hybrid_started) * 1000, 3)

                candidate_started = time.perf_counter()
                candidate_pool_hits = retrieve(
                    case["question"], strategy,
                    top_k=hybrid_settings.candidate_k or args.top_k,
                    backend=backend, config=baseline_settings,
                )
                candidate_pool_latency = round(
                    (time.perf_counter() - candidate_started) * 1000, 3
                )
                baseline_metrics = hit_metrics(baseline_hits, gold_ids)
                candidate_pool_metrics = hit_metrics(candidate_pool_hits, gold_ids)
                candidate_pool_gold_ranks = [
                    rank for rank, item in enumerate(candidate_pool_hits, 1)
                    if item["chunk_id"] in set(gold_ids)
                ]
                hybrid_metrics = hit_metrics(hybrid_hits, gold_ids)
                generation_chunks = to_generation_chunks(hybrid_hits)
                for item in generation_chunks:
                    if (not ID_PATTERN.fullmatch(item["doc_id"])
                            or not ID_PATTERN.fullmatch(item["chunk_id"])):
                        raise RuntimeError(f"{case['qid']}/{strategy}: invalid M4 citation ID.")

                retrieval_results.append({
                    "qid": case["qid"],
                    "question": case["question"],
                    "reference_answer": case["reference_answer"],
                    "doc_id": case["doc_id"],
                    "stream": strategy,
                    "data_status": "official_m1_committed_corpus",
                    "gold_chunk_ids": gold_ids,
                    "top_k": args.top_k,
                    "baseline": {
                        "latency_ms": baseline_latency,
                        **baseline_metrics,
                        "results": baseline_hits,
                    },
                    "candidate_pool": {
                        "candidate_k": hybrid_settings.candidate_k or args.top_k,
                        "latency_ms": candidate_pool_latency,
                        "gold_ranks": candidate_pool_gold_ranks,
                        "candidate_recall": int(bool(candidate_pool_gold_ranks)),
                        "candidate_ids_and_scores": [
                            {"rank": rank, "chunk_id": item["chunk_id"], "score": item["score"]}
                            for rank, item in enumerate(candidate_pool_hits, 1)
                        ],
                    },
                    "hybrid": {
                        "latency_ms": hybrid_latency,
                        "candidate_k": hybrid_settings.candidate_k or args.top_k,
                        "rerank_method": hybrid_settings.rerank_method,
                        "semantic_weight": hybrid_settings.semantic_weight,
                        "location_weight": hybrid_settings.location_weight,
                        **hybrid_metrics,
                        "results": hybrid_hits,
                    },
                    "generation_chunks": generation_chunks,
                })
                handoff_records.append({
                    "qid": case["qid"],
                    "question": case["question"],
                    "stream": strategy,
                    "retrieved_chunks": generation_chunks,
                    "source_doc_id": case["doc_id"],
                    "gold_chunk_ids": gold_ids,
                    "source_m1_commit": args.m1_commit,
                    "rerank_method": hybrid_settings.rerank_method,
                })
    finally:
        backend.close()

    write_jsonl(output_dir / "retrieval_results.jsonl", retrieval_results)
    write_jsonl(output_dir / "m4_handoff.jsonl", handoff_records)

    summary: dict[str, Any] = {
        "dataset": "official_m1_data",
        "question_count": len(m1_qa),
        "queries": len(retrieval_results),
        "top_k": args.top_k,
        "candidate_k": hybrid_settings.candidate_k or args.top_k,
        "rerank_method": hybrid_settings.rerank_method,
        "semantic_weight": hybrid_settings.semantic_weight,
        "location_weight": hybrid_settings.location_weight,
        "streams": {},
    }
    for strategy in ("A", "B"):
        items = [item for item in retrieval_results if item["stream"] == strategy]
        summary["streams"][strategy] = {
            "chunk_count": m1_validation["strategies"][strategy]["chunk_count"],
            "questions_scored": len(items),
            "baseline_hit_at_k": {
                str(k): mean([float(item["baseline"]["hit_at_k"][str(k)]) for item in items])
                for k in (1, 3, 5)
            },
            "candidate_recall_at_100": mean([
                float(item["candidate_pool"]["candidate_recall"]) for item in items
            ]),
            "candidate_mean_latency_ms": mean([
                item["candidate_pool"]["latency_ms"] for item in items
            ]),
            "hybrid_hit_at_k": {
                str(k): mean([float(item["hybrid"]["hit_at_k"][str(k)]) for item in items])
                for k in (1, 3, 5)
            },
            "baseline_gold_recall_at_5": mean([
                item["baseline"]["gold_recall_at_k"]["5"] for item in items
            ]),
            "hybrid_gold_recall_at_5": mean([
                item["hybrid"]["gold_recall_at_k"]["5"] for item in items
            ]),
            "baseline_all_gold_at_5": mean([
                item["baseline"]["all_gold_at_k"]["5"] for item in items
            ]),
            "hybrid_all_gold_at_5": mean([
                item["hybrid"]["all_gold_at_k"]["5"] for item in items
            ]),
            "baseline_mrr_at_5": mean([item["baseline"]["reciprocal_rank_at_5"] for item in items]),
            "hybrid_mrr_at_5": mean([item["hybrid"]["reciprocal_rank_at_5"] for item in items]),
            "baseline_mean_latency_ms": mean([item["baseline"]["latency_ms"] for item in items]),
            "hybrid_mean_latency_ms": mean([item["hybrid"]["latency_ms"] for item in items]),
            "per_question": [{
                "qid": item["qid"],
                "baseline_hit_at_k": item["baseline"]["hit_at_k"],
                "hybrid_hit_at_k": item["hybrid"]["hit_at_k"],
                "baseline_first_gold_rank": item["baseline"]["first_gold_rank"],
                "hybrid_first_gold_rank": item["hybrid"]["first_gold_rank"],
            } for item in items],
        }
    (output_dir / "retrieval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    run_manifest = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_status": "official_m1_committed_corpus",
        "m1": {
            "branch": "m1-data",
            "commit": args.m1_commit,
            "source_manifest_sha256": m1_validation["manifest_sha256"],
            "data_validation": m1_validation,
            "chunks_are_byte_identical_to_m1": True,
        },
        "embedding": {
            "provider": embedder.provider,
            "model": cfg.get("embedding.model"),
            "model_id": embedder.model_id,
            "revision": cfg.get("embedding.revision"),
            "dimension": embedder.dim,
            "normalize": embedder.normalize,
            "document_prefix": embedder.document_prefix,
            "query_prefix": embedder.query_prefix,
        },
        "vector_store": {
            "backend": cfg.get("vector_store.backend"),
            "metric": cfg.get("vector_store.metric"),
            "score_type": cfg.get("vector_store.score_type"),
            "config_fingerprint": cfg.fingerprint(),
            "index_manifest": index_manifest,
            "m2_verification": {
                "checks": len(verification),
                "passed": len(verification) - len(failed),
                "failed": len(failed),
            },
        },
        "resolved_config": {
            "path": "resolved_config.yaml",
            "sha256": sha256_file(resolved_config_path),
        },
        "retrieval": {
            "top_k": args.top_k,
            "candidate_k": hybrid_settings.candidate_k,
            "rerank_method": hybrid_settings.rerank_method,
            "semantic_weight": hybrid_settings.semantic_weight,
            "location_weight": hybrid_settings.location_weight,
            "baseline": "M2 cosine similarity top-k",
            "hybrid": (
                "55% normalized semantic score + 45% normalized BM25; "
                "BM25 combines chunk-text score + location_weight * section-location score"
            ),
        },
        "evaluation_scope": {
            "question_source": "M1 data/eval/m1_candidate_qa_mapped.jsonl",
            "question_count": len(m1_qa),
            "questions_are_m1_candidates_not_final_m5_set": True,
            "gold_labels": "M1's explicit chunk_id_A and chunk_id_B mappings",
            "metrics": [
                "Hit@1", "Hit@3", "Hit@5", "gold_recall@5",
                "all_gold@5", "MRR@5", "latency_ms",
            ],
        },
        "summary": summary,
        "limitations": [
            "This is the official committed M1 four-document corpus, not the final M5 evaluation set.",
            "Only four M1 candidate QA questions are currently available; M5 must review and expand the evaluation set to the project target.",
            "The section-location weight is calibrated on the same four M1 candidate questions; M5 must validate it on a held-out evaluation set before making general accuracy claims.",
            "The M4 handoff is validated separately with M4's production input gate; no LLM credentials or paid generation call are used in this run.",
        ],
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    result = {
        "output_dir": str(output_dir),
        "m1_commit": args.m1_commit,
        "m1_validation": {
            "A_chunks": m1_validation["strategies"]["A"]["chunk_count"],
            "B_chunks": m1_validation["strategies"]["B"]["chunk_count"],
            "qa_questions": len(m1_qa),
            "offset_errors_A": m1_validation["strategies"]["A"]["offset_correspondence_errors"],
            "offset_errors_B": m1_validation["strategies"]["B"]["offset_correspondence_errors"],
        },
        "embedding_model": embedder.model_id,
        "m2_verification": run_manifest["vector_store"]["m2_verification"],
        "retrieval_summary": summary,
        "m4_handoff_records": len(handoff_records),
        "artifact_files": [
            "data/chunks/A.jsonl", "data/chunks/B.jsonl", "data/clean/",
            "data/raw/", "data/manifest.csv", "data/eval/m1_candidate_qa_mapped.jsonl",
            "artifacts/vector_db/", "resolved_config.yaml", "m1_validation.json", "m2_verification.json",
            "retrieval_results.jsonl", "m4_handoff.jsonl", "retrieval_summary.json",
            "run_manifest.json",
        ],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return run_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run M3 against M1's exact committed A/B chunks through M2's real FastEmbed adapter."
    )
    parser.add_argument("--m1-root", type=Path, required=True)
    parser.add_argument("--m1-commit", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)
    if args.top_k < 5:
        parser.error("--top-k must be at least 5 so Hit@5 is measured.")
    try:
        run(args)
        return 0
    except Exception as exc:
        print(f"OFFICIAL M1 M3 RUN FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
