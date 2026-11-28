"""M2 command-line tool: embed M1's chunks and manage the A/B vector stores.

Typical use (from the project root)::

    # 1. real run, once M1 has delivered data/chunks/{A,B}.jsonl
    python -m src.embed_index build --strategies A B
    python -m src.embed_index verify
    python -m src.embed_index stats

    # 2. offline smoke test before M1 / the model is ready
    python -m src.make_demo_chunks
    python -m src.embed_index build --demo --backend hash
    python -m src.embed_index verify --demo --backend hash
    python -m src.embed_index search --demo --backend hash -s A -q "Victoria Peak"

    # 3. schema check only (no model, no DB writes) — use this on M1's handoff
    python -m src.embed_index validate

Exit codes: 0 = ok, 1 = verification failed, 2 = configuration/usage error.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

# Allow both "python -m src.embed_index" and "python src/embed_index.py".
if __package__ in (None, ""):  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.config import Config, ConfigError, load_config
from src.embeddings import (BaseEmbedder, EmbeddingCache, EmbeddingError,
                            build_embedder, l2_normalize, retry_call)
from src.vector_store import (CollectionNotFoundError, DimensionMismatchError,
                              UnknownStrategyError, VectorStore,
                              VectorStoreError, sha1_file, sha1_text)

LOGGER = logging.getLogger("m2.embed_index")

EXIT_OK = 0
EXIT_VERIFY_FAILED = 1
EXIT_USAGE = 2


class ChunkFileError(RuntimeError):
    """M1's chunk file is missing or not valid JSONL."""


class BuildError(RuntimeError):
    """One or more strategies could not be built."""


# --------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------- #
def setup_logging(log_dir: Optional[Path] = None, verbose: bool = False) -> None:
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d")
        handlers.append(logging.FileHandler(
            str(log_dir / "embed_{}.log".format(stamp)), encoding="utf-8"))
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)-18s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


# --------------------------------------------------------------------------- #
# reading + validating M1 output
# --------------------------------------------------------------------------- #
def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ChunkFileError("{}:{}: invalid JSON ({})".format(path, lineno, exc))
            if not isinstance(item, dict):
                raise ChunkFileError("{}:{}: expected a JSON object".format(path, lineno))
            item["__line__"] = lineno
            yield item


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).strip()


def validate_chunks(path: Path, strategy: str, required: Sequence[str],
                    min_chars: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]],
                                              List[Dict[str, Any]]]:
    """Return (records, rejected, notes).

    ``rejected`` items are excluded from the index and must be reported in
    docs/vector_store.md; ``notes`` are non-fatal repairs (e.g. a missing
    strategy_id that was filled from the file name).
    """
    if not Path(path).exists():
        raise ChunkFileError("chunk file not found: {}".format(path))

    records: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    notes: List[Dict[str, Any]] = []
    seen: Dict[str, str] = {}

    for raw in iter_jsonl(path):
        line = raw.pop("__line__", 0)
        chunk_id = _as_text(raw.get("chunk_id"))
        missing = [field for field in required if field not in raw and field != "strategy_id"]
        if missing:
            rejected.append({"line": line, "chunk_id": chunk_id or None,
                             "reason": "missing_field:" + ",".join(missing)})
            continue
        if not chunk_id:
            rejected.append({"line": line, "chunk_id": None, "reason": "empty_chunk_id"})
            continue

        text = _as_text(raw.get("text"))
        if len(text) < min_chars:
            rejected.append({"line": line, "chunk_id": chunk_id,
                             "reason": "text_too_short:{}<{}".format(len(text), min_chars)})
            continue

        declared = _as_text(raw.get("strategy_id"))
        if not declared:
            notes.append({"chunk_id": chunk_id,
                          "note": "strategy_id missing, filled with {!r}".format(strategy)})
        elif declared != strategy:
            rejected.append({"line": line, "chunk_id": chunk_id,
                             "reason": "strategy_mismatch:{}!={}".format(declared, strategy)})
            continue

        if chunk_id in seen:
            if seen[chunk_id] == text:
                notes.append({"chunk_id": chunk_id, "note": "duplicate chunk_id dropped"})
                continue
            rejected.append({"line": line, "chunk_id": chunk_id,
                             "reason": "duplicate_chunk_id_conflicting_text"})
            continue
        seen[chunk_id] = text

        record = dict(raw)
        record.update({
            "chunk_id": chunk_id,
            "doc_id": _as_text(raw.get("doc_id")),
            "strategy_id": strategy,
            "text": text,
            "source": _as_text(raw.get("source")),
            "location": _as_text(raw.get("location")),
        })
        if not record["doc_id"]:
            rejected.append({"line": line, "chunk_id": chunk_id, "reason": "empty_doc_id"})
            continue
        records.append(record)

    return records, rejected, notes


# --------------------------------------------------------------------------- #
# embedding with cache + retry
# --------------------------------------------------------------------------- #
def embed_records(embedder: BaseEmbedder, cache: EmbeddingCache,
                  records: Sequence[Dict[str, Any]], batch_size: int = 32,
                  max_attempts: int = 3) -> Tuple[List[Optional[np.ndarray]], int,
                                                  List[Dict[str, Any]]]:
    """Embed documents, reusing the cache. Returns (vectors, n_cached, failures)."""
    texts = [embedder.document_text(record["text"]) for record in records]
    cached = cache.get_many(texts)
    vectors: List[Optional[np.ndarray]] = [None] * len(records)
    failures: List[Dict[str, Any]] = []
    n_cached = 0

    pending: List[int] = []
    for index, text in enumerate(texts):
        hit = cached.get(cache.key_for(cache.model_id, text))
        if hit is not None:
            vectors[index] = hit
            n_cached += 1
        else:
            pending.append(index)

    LOGGER.info("embedding: %d chunks, %d from cache, %d to compute",
                len(records), n_cached, len(pending))

    for start in range(0, len(pending), batch_size):
        batch_index = pending[start:start + batch_size]
        batch_texts = [texts[i] for i in batch_index]
        try:
            batch_vectors = retry_call(
                lambda: embedder.encode_raw(batch_texts),
                attempts=max_attempts,
                what="embedding batch [{}:{}]".format(start, start + len(batch_index)),
            )
            batch_vectors = np.asarray(batch_vectors, dtype=np.float32)
            if batch_vectors.shape[0] != len(batch_texts):
                raise EmbeddingError("batch returned {} vectors for {} inputs".format(
                    batch_vectors.shape[0], len(batch_texts)))
        except Exception as exc:  # noqa: BLE001 - isolate the bad item(s)
            LOGGER.error("batch failed, retrying item by item: %s", exc)
            batch_vectors = np.zeros((len(batch_texts), embedder.dim), dtype=np.float32)
            for offset, text in enumerate(batch_texts):
                chunk_id = records[batch_index[offset]]["chunk_id"]
                try:
                    single = embedder.encode_raw([text])
                    batch_vectors[offset] = np.asarray(single, dtype=np.float32)[0]
                except Exception as item_exc:  # noqa: BLE001
                    batch_index[offset] = -1
                    failures.append({
                        "chunk_id": chunk_id,
                        "reason": "embedding_failed:{}".format(item_exc),
                    })

        fresh: List[Tuple[str, np.ndarray]] = []
        for offset, index in enumerate(batch_index):
            if index < 0:
                continue
            vector = np.asarray(batch_vectors[offset], dtype=np.float32)
            if vector.shape[0] != embedder.dim:
                failures.append({"chunk_id": records[index]["chunk_id"],
                                 "reason": "dim_mismatch:{}!={}".format(
                                     vector.shape[0], embedder.dim)})
                continue
            if embedder.normalize:
                vector = l2_normalize(vector)
            vectors[index] = vector
            fresh.append((texts[index], vector))
        cache.put_many(fresh)
        done = min(start + len(batch_index), len(pending))
        LOGGER.info("  %d/%d new vectors done", done, len(pending))

    return vectors, n_cached, failures


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def build(cfg: Config, strategies: Optional[Sequence[str]] = None,
          chunks_dir: Optional[Path] = None, rebuild: bool = True,
          limit: Optional[int] = None, backend: Optional[str] = None,
          strict: bool = False, demo: bool = False,
          embedder: Optional[BaseEmbedder] = None) -> Dict[str, Any]:
    """Embed ``{strategy}.jsonl`` into one isolated store per strategy."""
    strategies = list(strategies or cfg.get("corpus.strategies") or [])
    if not strategies:
        raise BuildError("no strategies to build")

    chunk_root = Path(chunks_dir) if chunks_dir else cfg.path("corpus.chunks_dir")
    store = VectorStore.from_config(cfg)
    embedder = embedder or build_embedder(cfg, backend)
    cache_path = cfg.path("index.cache_dir") / "embeddings.sqlite3"
    cache = EmbeddingCache(cache_path, embedder.model_id)
    required = cfg.get("corpus.required_fields") or []
    min_chars = int(cfg.get("corpus.min_chunk_chars", 1))
    batch_size = int(cfg.get("embedding.batch_size", 32))

    LOGGER.info("embedder  : %s (dim=%d, normalize=%s)",
                embedder.model_id, embedder.dim, embedder.normalize)
    LOGGER.info("chunks dir: %s", chunk_root)
    LOGGER.info("store root: %s", store.root)

    manifest = store.manifest()
    if manifest.get("config_fingerprint") not in (None, cfg.fingerprint()):
        LOGGER.warning("existing manifest was built with a different config fingerprint "
                       "(%s -> %s); rebuilding all strategies is recommended",
                       manifest.get("config_fingerprint"), cfg.fingerprint())

    manifest.update({
        "schema_version": 1,
        "generated_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_fingerprint": cfg.fingerprint(),
        "embedding": {
            "provider": embedder.provider,
            "model": embedder.model_name,
            "model_id": embedder.model_id,
            "dim": embedder.dim,
            "normalized": embedder.normalize,
            "query_prefix": embedder.query_prefix,
            "document_prefix": embedder.document_prefix,
            "max_length": embedder.max_length,
        },
        "score": {
            "metric": store.metric,
            "type": store.score_type,
            "sort": "asc" if store.score_type == "distance" else "desc",
            "range": [-1.0, 1.0] if store.metric == "cosine" else None,
        },
        "demo": bool(demo),
        "strategies": dict(manifest.get("strategies") or {}),
    })

    errors: List[str] = []
    for strategy in strategies:
        path = Path(chunk_root) / "{}.jsonl".format(strategy)
        try:
            records, rejected, notes = validate_chunks(path, strategy, required, min_chars)
        except ChunkFileError as exc:
            errors.append(str(exc))
            LOGGER.error("%s", exc)
            continue

        for note in notes:
            LOGGER.warning("[%s] %s: %s", strategy, note["chunk_id"], note["note"])
        for item in rejected:
            LOGGER.warning("[%s] rejected %s: %s", strategy, item.get("chunk_id"), item["reason"])
        if not records:
            errors.append("{}: no valid chunks in {}".format(strategy, path))
            continue
        if limit:
            records = records[:limit]
            LOGGER.warning("[%s] --limit active: only the first %d chunks", strategy, limit)

        vectors, n_cached, failures = embed_records(
            embedder, cache, records, batch_size=batch_size)
        if failures:
            LOGGER.error("[%s] %d chunk(s) failed to embed", strategy, len(failures))

        payload: List[Dict[str, Any]] = []
        for record, vector in zip(records, vectors):
            if vector is None:
                continue
            prepared = embedder.document_text(record["text"])
            n_tokens = embedder.count_tokens(prepared)
            truncated = bool(embedder.max_length and n_tokens
                             and n_tokens > embedder.max_length)
            payload.append({
                "chunk_id": record["chunk_id"],
                "doc_id": record["doc_id"],
                "strategy_id": strategy,
                "text": record["text"],
                "source": record["source"],
                "location": record["location"],
                "n_chars": len(record["text"]),
                "n_tokens": n_tokens,
                "truncated": truncated,
                "vector": vector,
                "meta": {k: v for k, v in record.items()
                         if k not in ("chunk_id", "doc_id", "strategy_id", "text",
                                      "source", "location")},
            })

        if not payload:
            errors.append("{}: every chunk failed to embed".format(strategy))
            continue

        index = store.open(strategy, create=True)
        extra_meta = {
            "source_file": str(path),
            "source_sha1": sha1_file(path),
            "config_fingerprint": cfg.fingerprint(),
            "demo": "1" if demo else "0",
            "n_source_records": len(records),
            "n_rejected": len(rejected),
            "n_failed": len(failures),
        }
        if rebuild:
            written = index.replace_all(payload, embedder.model_id, embedder.dim,
                                        embedder.normalize, extra_meta)
        else:
            written = index.upsert(payload, embedder.model_id, embedder.dim,
                                   embedder.normalize, extra_meta)

        stored = len(index)
        if written != stored and rebuild:
            errors.append("{}: wrote {} rows but store has {}".format(strategy, written, stored))
        if stored != len(payload) and rebuild:
            errors.append("{}: store has {} rows, expected {}".format(
                strategy, stored, len(payload)))

        stats = index.stats()
        manifest["strategies"][strategy] = {
            "collection": index.path.stem,
            "file": index.path.name,
            "n_chunks": stored,
            "n_source_records": len(records),
            "n_rejected": len(rejected),
            "n_failed": len(failures),
            "n_cached": n_cached,
            "dim": stats["dim"],
            "avg_chars": stats["avg_chars"],
            "avg_tokens": stats["avg_tokens"],
            "n_truncated": stats["n_truncated"],
            "n_docs": stats["n_docs"],
            "built_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_file": str(path),
            "source_sha1": extra_meta["source_sha1"],
            "rejected": rejected[:50],
            "failures": failures[:50],
        }
        LOGGER.info("[%s] stored %d chunks (rejected %d, failed %d, cached %d)",
                    strategy, stored, len(rejected), len(failures), n_cached)

        if strict and (rejected or failures):
            errors.append("{}: --strict set and {} chunk(s) were excluded".format(
                strategy, len(rejected) + len(failures)))

    cache.close()
    store.write_manifest(manifest)
    store.close()

    if errors:
        raise BuildError("build finished with errors:\n  - " + "\n  - ".join(errors))
    return manifest


# --------------------------------------------------------------------------- #
# verify
# --------------------------------------------------------------------------- #
def verify(cfg: Config, strategies: Optional[Sequence[str]] = None, sample: int = 5,
           embedder: Optional[BaseEmbedder] = None,
           chunks_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Run the acceptance checks required by the M2 hand-off."""
    strategies = list(strategies or cfg.get("corpus.strategies") or [])
    store = VectorStore.from_config(cfg)
    manifest = store.manifest()
    chunk_root = Path(chunks_dir) if chunks_dir else cfg.path("corpus.chunks_dir")
    results: List[Dict[str, Any]] = []

    def check(name: str, ok: bool, detail: str = "", strategy: str = "-") -> None:
        results.append({"check": name, "strategy": strategy, "ok": bool(ok), "detail": detail})

    for strategy in strategies:
        try:
            index = store.open(strategy)
        except (CollectionNotFoundError, UnknownStrategyError) as exc:
            check("index_exists", False, str(exc).splitlines()[0], strategy)
            continue
        entry = (manifest.get("strategies") or {}).get(strategy, {})
        check("index_exists", True, str(index.path), strategy)
        check("manifest_entry", bool(entry), "present" if entry else "missing from manifest.json",
              strategy)
        if entry:
            check("count_matches_manifest", entry.get("n_chunks") == len(index),
                  "{} rows vs manifest {}".format(len(index), entry.get("n_chunks")), strategy)

        if embedder is not None:
            check("dim_matches_embedder", index.dim == embedder.dim,
                  "index {} vs embedder {}".format(index.dim, embedder.dim), strategy)
            check("model_matches_embedder", index.model_id == embedder.model_id,
                  "index {} vs embedder {}".format(index.model_id, embedder.model_id),
                  strategy)

        strategy_column = {row["strategy_id"] for row in index.iter_records()}
        check("no_cross_strategy_rows", strategy_column <= {strategy},
              "strategy_id values: {}".format(sorted(strategy_column)), strategy)

        source_map: Dict[str, str] = {}
        source_path = Path(chunk_root) / "{}.jsonl".format(strategy)
        if source_path.exists():
            for raw in iter_jsonl(source_path):
                source_map[_as_text(raw.get("chunk_id"))] = _as_text(raw.get("text"))

        samples = index.sample(sample, seed=20261114)
        bad_text = [item["chunk_id"] for item in samples
                    if sha1_text(item["text"]) != item["text_sha1"]]
        check("sample_text_hash", not bad_text,
              "{} sampled, {} hash mismatches".format(len(samples), len(bad_text)), strategy)

        if source_map:
            mismatched = [item["chunk_id"] for item in samples
                          if item["chunk_id"] not in source_map
                          or source_map[item["chunk_id"]] != item["text"]]
            check("sample_matches_m1", not mismatched,
                  "{} checked, {} mismatched".format(len(samples), len(mismatched)), strategy)

        self_hits = 0
        with_vectors = {row["chunk_id"]: row["vector"]
                        for row in index.iter_records(with_vectors=True)}
        for item in samples[:3]:
            target = with_vectors.get(item["chunk_id"])
            if target is None:
                continue
            hits = index.search(target, top_k=1)
            if hits and hits[0]["chunk_id"] == item["chunk_id"]:
                self_hits += 1
        check("self_retrieval_rank1", self_hits == min(3, len(samples)),
              "{}/{} queries returned their own chunk first".format(
                  self_hits, min(3, len(samples))), strategy)

        check("score_contract", index.score_type in ("similarity", "distance"),
              "score_type={} metric={} sort={}".format(
                  index.score_type, index.metric,
                  "asc" if index.score_type == "distance" else "desc"), strategy)

    if len(strategies) >= 2:
        try:
            left = {item["chunk_id"] for item in store.open(strategies[0]).iter_records()}
            right = {item["chunk_id"] for item in store.open(strategies[1]).iter_records()}
            check("strategies_are_disjoint", not (left & right),
                  "{} shared chunk_ids".format(len(left & right)), "A/B")
        except VectorStoreError as exc:
            check("strategies_are_disjoint", False, str(exc), "A/B")

    store.close()
    return results


def print_verify(results: Sequence[Dict[str, Any]]) -> bool:
    width = max(len(item["check"]) for item in results) if results else 10
    print()
    print("{:<6} {:<8} {:<{w}} {}".format("RESULT", "STRAT", "CHECK", "DETAIL", w=width))
    print("-" * (6 + 8 + width + 40))
    for item in results:
        print("{:<6} {:<8} {:<{w}} {}".format(
            "PASS" if item["ok"] else "FAIL", item["strategy"], item["check"],
            item["detail"], w=width))
    ok = all(item["ok"] for item in results)
    print()
    print("RESULT:", "ALL CHECKS PASSED" if ok else "FAILED")
    return ok


# --------------------------------------------------------------------------- #
# stats / search / validate
# --------------------------------------------------------------------------- #
def print_stats(cfg: Config, strategies: Optional[Sequence[str]] = None) -> None:
    store = VectorStore.from_config(cfg)
    strategies = list(strategies or store.available())
    if not strategies:
        print("no index found under {}".format(store.root))
        print("build one with:  python -m src.embed_index build")
        return
    print()
    header = "{:<4} {:>8} {:>6} {:>6} {:>9} {:>8} {:>6} {:>10}  {}".format(
        "STRAT", "CHUNKS", "DOCS", "DIM", "AVG_CHARS", "AVG_TOK", "TRUNC", "MODEL", "FILE")
    print(header)
    print("-" * len(header))
    for strategy in strategies:
        stats = store.open(strategy).stats()
        print("{:<4} {:>8} {:>6} {:>6} {:>9} {:>8} {:>6} {:>10}  {}".format(
            strategy, stats["n_chunks"], stats["n_docs"], stats["dim"] or "-",
            stats["avg_chars"], "-" if stats["avg_tokens"] is None else stats["avg_tokens"],
            stats["n_truncated"], (stats["model_id"] or "-").split("@")[0][-10:],
            Path(stats["path"]).name))
    manifest = store.manifest()
    print()
    print("config_fingerprint:", manifest.get("config_fingerprint"))
    print("score contract    :", (manifest.get("score") or {}).get("type"),
          "|", (manifest.get("score") or {}).get("metric"),
          "| sort", (manifest.get("score") or {}).get("sort"))
    if manifest.get("demo"):
        print("*** THIS IS A DEMO INDEX (synthetic chunks). Do not submit it. ***")
    store.close()


def search(cfg: Config, strategy: str, query: str, top_k: Optional[int] = None,
           backend: Optional[str] = None,
           embedder: Optional[BaseEmbedder] = None) -> List[Dict[str, Any]]:
    embedder = embedder or build_embedder(cfg, backend)
    store = VectorStore.from_config(cfg)
    hits = store.search(strategy, embedder.encode_query(query), top_k=top_k)
    store.close()
    return hits


class Retriever:
    """Embedder + stores loaded once; this is the object M3 should keep.

    ``search()`` above rebuilds the embedding model on every call, which is
    fine for a CLI self-test but far too slow for a question loop.  M3 should
    create one :class:`Retriever` at start-up and reuse it::

        from src.embed_index import build_retriever
        with build_retriever(cfg) as retriever:
            hits = retriever.search("Where does the Peak Tram start?", "A", top_k=5)

    The returned dicts are exactly :meth:`VectorStore.search` hits, so the
    field contract is unchanged.
    """

    def __init__(self, cfg: Config, backend: Optional[str] = None,
                 embedder: Optional[BaseEmbedder] = None):
        self.cfg = cfg
        self.embedder = embedder or build_embedder(cfg, backend)
        self.store = VectorStore.from_config(cfg)
        self._check_compatibility()

    def _check_compatibility(self) -> None:
        """Fail loudly if the built index used a different model/dim."""
        for strategy in self.store.available():
            index = self.store.open(strategy)
            if index.dim is not None and index.dim != self.embedder.dim:
                raise DimensionMismatchError(
                    "index {!r} has dim {} but the configured embedder {} has dim {}. "
                    "Rebuild with: python -m src.embed_index build".format(
                        strategy, index.dim, self.embedder.model_id, self.embedder.dim))
            if index.model_id and index.model_id != self.embedder.model_id:
                LOGGER.warning(
                    "index %r was built with %s but the embedder is %s; "
                    "scores are meaningless until you rebuild",
                    strategy, index.model_id, self.embedder.model_id)

    def strategies(self) -> List[str]:
        return self.store.available()

    def search(self, question: str, strategy_id: str,
               top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        return self.store.search(strategy_id, self.embedder.encode_query(question),
                                 top_k=top_k)

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "Retriever":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def build_retriever(cfg: Config, backend: Optional[str] = None) -> Retriever:
    """Convenience factory so M3 does not need to know about embedders."""
    return Retriever(cfg, backend=backend)


def cmd_doctor(cfg: Config, strategies: Optional[Sequence[str]] = None,
               chunks_dir: Optional[Path] = None) -> int:
    """Print everything a teammate needs to know before running the pipeline."""
    import platform
    import numpy

    print("python      :", platform.python_version(), "|", platform.platform())
    print("numpy       :", numpy.__version__)
    try:
        import yaml  # noqa: F401
        print("PyYAML      :", getattr(yaml, "__version__", "installed"))
    except ImportError:
        print("PyYAML      : MISSING (pip install pyyaml)")
    print("config      :", cfg.source)
    print("fingerprint :", cfg.fingerprint())

    backends = {
        "fastembed": "fastembed",
        "sentence_transformers": "sentence_transformers",
        "openai": "openai (HTTP only, no package needed)",
    }
    for label, module in backends.items():
        if module.endswith("needed)"):
            print("backend {:<22} {}".format(label, module))
            continue
        try:
            __import__(module)
            print("backend {:<22} installed".format(label))
        except ImportError:
            print("backend {:<22} NOT installed".format(label))
    print("backend {:<22} always available (smoke tests only)".format("hash"))

    configured = cfg.get("embedding.provider", "sentence_transformers")
    print("configured  : provider={} model={} dim={} metric={} score_type={}".format(
        configured, cfg.get("embedding.model"), cfg.get("embedding.dim"),
        cfg.get("vector_store.metric"), cfg.get("vector_store.score_type")))
    print("prefixes    : query={!r} document={!r}".format(
        cfg.get("embedding.query_prefix") or "",
        cfg.get("embedding.document_prefix") or ""))

    store = VectorStore.from_config(cfg)
    root = Path(chunks_dir) if chunks_dir else cfg.path("corpus.chunks_dir")
    print("\nchunks dir  :", root)
    for strategy in list(strategies or cfg.get("corpus.strategies") or []):
        path = root / "{}.jsonl".format(strategy)
        n_lines = sum(1 for line in path.open(encoding="utf-8") if line.strip()) \
            if path.exists() else None
        state = "{} lines".format(n_lines) if n_lines is not None else "MISSING"
        index_state = "no index"
        if store.exists(strategy):
            index = store.open(strategy)
            index_state = "{} rows, dim={}, {}".format(
                len(index), index.dim, index.model_id)
        print("  strategy {:<4} file: {:<12} index: {}".format(strategy, state, index_state))

    manifest = store.manifest()
    if manifest.get("demo"):
        print("\n*** manifest says this is a DEMO build - do not submit it ***")
    store.close()

    def check(ok: bool, message: str) -> None:
        print(("  OK   " if ok else "  TODO ") + message)

    print("\nnext steps:")
    check(all((root / "{}.jsonl".format(s)).exists()
              for s in (strategies or cfg.get("corpus.strategies") or [])),
          "M1 chunks present under {}".format(root))
    check(configured == "hash" or _provider_importable(configured),
          "embedding backend '{}' importable (else: pip install it)".format(configured))
    check(bool(manifest) and not manifest.get("demo"),
          "real (non-demo) index built (python -m src.embed_index build)")
    return EXIT_OK


def _provider_importable(provider: str) -> bool:
    module = {"fastembed": "fastembed",
              "sentence_transformers": "sentence_transformers"}.get(provider)
    if module is None:
        return True
    try:
        __import__(module)
        return True
    except ImportError:
        return False


def cmd_validate(cfg: Config, strategies: Optional[Sequence[str]] = None,
                 chunks_dir: Optional[Path] = None) -> int:
    strategies = list(strategies or cfg.get("corpus.strategies") or [])
    required = cfg.get("corpus.required_fields") or []
    min_chars = int(cfg.get("corpus.min_chunk_chars", 1))
    root = Path(chunks_dir) if chunks_dir else cfg.path("corpus.chunks_dir")
    ok = True
    for strategy in strategies:
        path = root / "{}.jsonl".format(strategy)
        try:
            records, rejected, notes = validate_chunks(path, strategy, required, min_chars)
        except ChunkFileError as exc:
            print("[{}] ERROR {}".format(strategy, exc))
            ok = False
            continue
        lengths = [len(item["text"]) for item in records] or [0]
        print("[{}] {}  valid={} rejected={} notes={}  chars min/avg/max = {}/{:.0f}/{}".format(
            strategy, path, len(records), len(rejected), len(notes),
            min(lengths), sum(lengths) / len(lengths), max(lengths)))
        for item in rejected[:10]:
            print("     rejected line {}: {} ({})".format(
                item.get("line"), item.get("chunk_id"), item["reason"]))
        for item in notes[:10]:
            print("     note {}: {}".format(item.get("chunk_id"), item["note"]))
    try:
        from src.m2_adapter import audit_chunk_ids
        id_warnings = audit_chunk_ids(cfg, chunks_dir=root)
    except Exception as exc:  # noqa: BLE001 - audit is advisory only
        LOGGER.debug("ID audit skipped: %s", exc)
        id_warnings = []
    if id_warnings:
        print("\nID WARNINGS ({}): M3/M4 accept only letters, digits, '_', '.', '-'"
              .format(len(id_warnings)))
        for warning in id_warnings[:20]:
            print("     " + warning)
        if len(id_warnings) > 20:
            print("     ... {} more".format(len(id_warnings) - 20))
    return EXIT_OK if ok else EXIT_VERIFY_FAILED


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _apply_demo(cfg: Config) -> None:
    cfg.override("corpus.chunks_dir", "data/chunks_demo")
    cfg.override("vector_store.root", "artifacts/vector_db_demo")
    LOGGER.warning("DEMO MODE: synthetic chunks + separate store root (artifacts/vector_db_demo)")


def _embedder_or_none(cfg: Config, backend: Optional[str]) -> Optional[BaseEmbedder]:
    try:
        return build_embedder(cfg, backend)
    except EmbeddingError as exc:
        LOGGER.warning("embedder unavailable, skipping model/dim checks: %s", exc)
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.embed_index",
        description="M2: embed M1 chunks and manage the A/B vector stores.")
    parser.add_argument("--config", default="config.yaml", help="path to config.yaml")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--strategies", "-s", nargs="+", default=None,
                       help="default: corpus.strategies from config")
        p.add_argument("--backend", default=None,
                       choices=["sentence_transformers", "fastembed", "openai", "hash"])
        p.add_argument("--demo", action="store_true",
                       help="use data/chunks_demo + artifacts/vector_db_demo")

    p_build = sub.add_parser("build", help="embed chunks and (re)build the stores")
    common(p_build)
    p_build.add_argument("--chunks-dir", default=None)
    p_build.add_argument("--limit", type=int, default=None, help="only the first N chunks")
    p_build.add_argument("--no-rebuild", action="store_true",
                         help="upsert instead of clear+insert")
    p_build.add_argument("--strict", action="store_true",
                         help="fail if any chunk is rejected or fails to embed")

    p_verify = sub.add_parser("verify", help="run the M2 acceptance checks")
    common(p_verify)
    p_verify.add_argument("--chunks-dir", default=None)
    p_verify.add_argument("--sample", type=int, default=5)

    p_stats = sub.add_parser("stats", help="show index sizes and metadata")
    p_stats.add_argument("--strategies", "-s", nargs="+", default=None)
    p_stats.add_argument("--demo", action="store_true")

    p_search = sub.add_parser("search", help="query one strategy (M2 self-test)")
    common(p_search)
    p_search.add_argument("--strategy", "-S", required=True)
    p_search.add_argument("--query", "-q", required=True)
    p_search.add_argument("--top-k", "-k", type=int, default=None)
    p_search.add_argument("--json", action="store_true", help="print raw JSON")

    p_validate = sub.add_parser("validate", help="schema check on M1 chunks (no embedding)")
    p_validate.add_argument("--strategies", "-s", nargs="+", default=None)
    p_validate.add_argument("--chunks-dir", default=None)
    p_validate.add_argument("--demo", action="store_true")

    p_doctor = sub.add_parser("doctor", help="environment / config / index readiness report")
    p_doctor.add_argument("--strategies", "-s", nargs="+", default=None)
    p_doctor.add_argument("--chunks-dir", default=None)
    p_doctor.add_argument("--demo", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print("config error: {}".format(exc), file=sys.stderr)
        return EXIT_USAGE

    if getattr(args, "demo", False):
        _apply_demo(cfg)
    setup_logging(cfg.path("index.log_dir"), args.verbose)

    try:
        if args.command == "doctor":
            return cmd_doctor(cfg, args.strategies, args.chunks_dir)

        if args.command == "build":
            build(cfg, strategies=args.strategies, chunks_dir=args.chunks_dir,
                  rebuild=not args.no_rebuild, limit=args.limit, backend=args.backend,
                  strict=args.strict, demo=args.demo)
            print_stats(cfg, args.strategies)
            return EXIT_OK

        if args.command == "verify":
            embedder = _embedder_or_none(cfg, args.backend)
            results = verify(cfg, strategies=args.strategies, sample=args.sample,
                             embedder=embedder, chunks_dir=args.chunks_dir)
            return EXIT_OK if print_verify(results) else EXIT_VERIFY_FAILED

        if args.command == "stats":
            print_stats(cfg, args.strategies)
            return EXIT_OK

        if args.command == "search":
            hits = search(cfg, args.strategy, args.query, args.top_k, args.backend)
            if args.json:
                print(json.dumps(hits, indent=2, ensure_ascii=False))
            else:
                if not hits:
                    print("no hits")
                for hit in hits:
                    print("#{rank} {score:.4f} [{strategy_id}] {chunk_id} ({doc_id}, {location})".format(
                        **hit))
                    print("    " + hit["text"][:160].replace("\n", " ") +
                          ("..." if len(hit["text"]) > 160 else ""))
            return EXIT_OK

        if args.command == "validate":
            return cmd_validate(cfg, args.strategies, args.chunks_dir)

    except (BuildError, ChunkFileError) as exc:
        LOGGER.error("%s", exc)
        return EXIT_USAGE
    except DimensionMismatchError as exc:
        LOGGER.error("dimension mismatch: %s", exc)
        return EXIT_USAGE
    except (VectorStoreError, UnknownStrategyError, CollectionNotFoundError) as exc:
        LOGGER.error("%s", exc)
        return EXIT_USAGE
    except EmbeddingError as exc:
        LOGGER.error("%s", exc)
        return EXIT_USAGE

    return EXIT_USAGE


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
