"""M3 question embedding and semantic retrieval.

M2 supplies a backend implementing embed_query() and search(). Keeping that
adapter injected allows M3 to be tested before M2's implementation is merged.
"""
from __future__ import annotations

import argparse
import importlib
from collections import Counter
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


class RetrievalError(RuntimeError):
    """Base class for M3 retrieval failures."""


class InvalidQuestionError(RetrievalError, ValueError):
    """Invalid question or A/B stream."""


class BackendConfigurationError(RetrievalError):
    """Missing or invalid M2 adapter/configuration."""


class BackendError(RetrievalError):
    """Embedding or vector-store operation failed."""


class InvalidBackendResultError(RetrievalError):
    """M2 returned malformed data."""


class RetrievalBackend(Protocol):
    def embed_query(self, text: str) -> Sequence[float]: ...
    def search(self, query_vector: Sequence[float], *, top_k: int,
               stream: str) -> Sequence[Mapping[str, Any]]: ...


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 5
    score_threshold: float | None = None
    store_similarity: bool = True
    query_prefix: str = ""
    max_top_k: int = 100
    candidate_k: int | None = None
    rerank_method: str = "none"
    semantic_weight: float = 0.55
    location_weight: float = 8.0

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any] | None) -> "RetrievalConfig":
        if config is None:
            return cls()
        if not isinstance(config, Mapping):
            raise BackendConfigurationError("Project config must be a mapping.")
        retrieval = config.get("retrieval", {}) or {}
        vector_store = config.get("vector_store", {}) or {}
        embedding = config.get("embedding", {}) or {}
        if not all(isinstance(x, Mapping) for x in (retrieval, vector_store, embedding)):
            raise BackendConfigurationError("retrieval/vector_store/embedding must be mappings.")
        settings = cls(
            top_k=retrieval.get("top_k", 5),
            score_threshold=retrieval.get("score_threshold"),
            store_similarity=vector_store.get("store_similarity", True),
            query_prefix=embedding.get("query_prefix", ""),
            max_top_k=vector_store.get("max_top_k", 100),
            candidate_k=retrieval.get("candidate_k"),
            rerank_method=retrieval.get("rerank_method", "none"),
            semantic_weight=retrieval.get("semantic_weight", 0.55),
            location_weight=retrieval.get("location_weight", 8.0),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise BackendConfigurationError("retrieval.top_k must be a positive integer.")
        if self.score_threshold is not None and (
            isinstance(self.score_threshold, bool)
            or not isinstance(self.score_threshold, Real)
            or not math.isfinite(float(self.score_threshold))
        ):
            raise BackendConfigurationError("score_threshold must be finite or null.")
        if not isinstance(self.store_similarity, bool):
            raise BackendConfigurationError("store_similarity must be true or false.")
        if not isinstance(self.query_prefix, str):
            raise BackendConfigurationError("query_prefix must be a string.")
        if (isinstance(self.max_top_k, bool) or not isinstance(self.max_top_k, int)
                or self.max_top_k < 1):
            raise BackendConfigurationError("vector_store.max_top_k must be a positive integer.")
        if self.top_k > self.max_top_k:
            raise BackendConfigurationError("retrieval.top_k must not exceed vector_store.max_top_k.")
        if self.candidate_k is not None:
            if (isinstance(self.candidate_k, bool) or not isinstance(self.candidate_k, int)
                    or self.candidate_k < self.top_k or self.candidate_k > self.max_top_k):
                raise BackendConfigurationError(
                    "retrieval.candidate_k must be between retrieval.top_k and vector_store.max_top_k."
                )
        if not isinstance(self.rerank_method, str) or self.rerank_method not in {"none", "hybrid_bm25"}:
            raise BackendConfigurationError(
                "retrieval.rerank_method must be 'none' or 'hybrid_bm25'."
            )
        if (isinstance(self.semantic_weight, bool)
                or not isinstance(self.semantic_weight, Real)
                or not math.isfinite(float(self.semantic_weight))
                or not 0.0 <= float(self.semantic_weight) <= 1.0):
            raise BackendConfigurationError("retrieval.semantic_weight must be between 0 and 1.")
        if (isinstance(self.location_weight, bool)
                or not isinstance(self.location_weight, Real)
                or not math.isfinite(float(self.location_weight))
                or float(self.location_weight) < 0.0):
            raise BackendConfigurationError("retrieval.location_weight must be a finite non-negative number.")


def _vector(values: Any) -> list[float]:
    if values is None or isinstance(values, (str, bytes)):
        raise InvalidBackendResultError("Embedding backend returned no numeric vector.")
    try:
        values = list(values)
    except TypeError:
        raise InvalidBackendResultError("Embedding must be an iterable of numbers.") from None
    if not values:
        raise InvalidBackendResultError("Embedding backend returned an empty vector.")
    output = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
            raise InvalidBackendResultError("Embedding contains a non-finite/non-numeric value.")
        output.append(float(value))
    return output


def _normalize_hits(raw_hits: Any, settings: RetrievalConfig, top_k: int,
                    stream: str) -> list[dict[str, Any]]:
    if raw_hits is None or isinstance(raw_hits, (str, bytes, Mapping)):
        raise InvalidBackendResultError("Search must return a sequence of result objects.")
    try:
        hits = list(raw_hits)
    except TypeError:
        raise InvalidBackendResultError("Search results are not iterable.") from None

    normalized: list[tuple[int, dict[str, Any]]] = []
    for index, hit in enumerate(hits):
        if not isinstance(hit, Mapping):
            raise InvalidBackendResultError(f"Search result #{index + 1} is not an object.")
        doc_id, chunk_id, text = hit.get("doc_id"), hit.get("chunk_id"), hit.get("text")
        if not all(isinstance(v, str) and v.strip() for v in (doc_id, chunk_id, text)):
            raise InvalidBackendResultError(f"Search result #{index + 1} needs doc_id, chunk_id and text.")
        if not _ID.fullmatch(doc_id) or not _ID.fullmatch(chunk_id):
            raise InvalidBackendResultError(f"Search result #{index + 1} has an ID incompatible with M4.")
        score = hit.get("score")
        if isinstance(score, bool) or not isinstance(score, Real) or not math.isfinite(float(score)):
            raise InvalidBackendResultError(f"Search result #{index + 1} needs a finite numeric score.")
        score = float(score)

        hit_stream = hit.get("strategy_id")
        if hit_stream is not None and (
            not isinstance(hit_stream, str) or hit_stream.upper() != stream
        ):
            raise InvalidBackendResultError(
                f"Search result #{index + 1} belongs to stream {hit_stream!r}, expected {stream!r}."
            )
        score_type = hit.get("score_type")
        expected_score_type = "similarity" if settings.store_similarity else "distance"
        if score_type is not None and score_type != expected_score_type:
            raise InvalidBackendResultError(
                f"Search result #{index + 1} score_type {score_type!r} conflicts with "
                f"configured {expected_score_type!r} ordering."
            )

        # Apply the threshold before de-duplication. Otherwise a low-scoring
        # duplicate appearing first could hide a later qualifying hit.
        if settings.score_threshold is not None:
            passes = score >= settings.score_threshold if settings.store_similarity else score <= settings.score_threshold
            if not passes:
                continue

        item: dict[str, Any] = {
            "doc_id": doc_id, "chunk_id": chunk_id, "text": text.strip(), "score": score
        }
        # M2 names its preserved M1 metadata field "meta"; accept both names
        # so the M3 result remains useful for citation and evaluation audits.
        metadata = hit.get("metadata", hit.get("meta"))
        if metadata is not None:
            if not isinstance(metadata, Mapping):
                raise InvalidBackendResultError(f"Search result #{index + 1} metadata must be an object.")
            if metadata:
                item["metadata"] = dict(metadata)
        for field in ("source", "location", "strategy_id", "score_type", "metric",
                      "n_chars", "n_tokens"):
            value = hit.get(field)
            if value is None and isinstance(metadata, Mapping):
                value = metadata.get(field)
            if value is not None:
                item[field] = value
        normalized.append((index, item))

    normalized.sort(key=lambda pair: (
        -pair[1]["score"] if settings.store_similarity else pair[1]["score"],
        pair[0],
    ))

    # Keep the best-ranked qualifying hit for each stable document/chunk ID.
    # Thresholding and de-duplication mean the result count can be below top_k.
    output: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for _, item in normalized:
        pair = (item["doc_id"], item["chunk_id"])
        if pair in seen:
            continue
        seen.add(pair)
        output.append(item)
        if len(output) >= top_k:
            break
    for rank, item in enumerate(output, start=1):
        item["rank"] = rank
    return output



_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
    "can", "could", "do", "does", "for", "from", "had", "has", "have",
    "how", "in", "into", "is", "it", "its", "list", "listed", "making",
    "of", "on", "or", "the", "their", "there", "these", "this", "those",
    "to", "was", "were", "what", "when", "where", "which", "who", "why",
    "with", "would", "you", "your", "guide", "kinds", "kind", "places",
    "place", "relative", "located", "contains", "contain", "include",
    "includes", "including", "about", "up",
}


def _lexical_tokens(value: str) -> list[str]:
    raw = re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", value.casefold())
    words: list[str] = []
    for token in raw:
        if re.fullmatch(r"[\u3400-\u9fff]+", token):
            words.append(token)
            words.extend(token[i:i + 2] for i in range(len(token) - 1))
        elif token not in _STOP_WORDS:
            words.append(token)
    tokens = list(words)
    for size in (2, 3):
        tokens.extend(
            "_".join(words[i:i + size])
            for i in range(len(words) - size + 1)
        )
    return tokens


def _hybrid_bm25_rerank(
    question: str,
    candidates: list[dict[str, Any]],
    settings: RetrievalConfig,
    top_k: int,
) -> list[dict[str, Any]]:
    """Rerank a vector candidate pool with a transparent BM25/semantic blend."""
    if not candidates:
        return []
    query_tokens = _lexical_tokens(question)
    # Score chunk text and M1's section/location metadata separately.
    # Section labels are especially important when M1 chunks start mid-section:
    # the heading may be absent from the chunk text but remains in "location".
    text_documents = [_lexical_tokens(item["text"]) for item in candidates]
    location_documents = [
        _lexical_tokens(str(item.get("location") or ""))
        for item in candidates
    ]

    def bm25_scores(documents: list[list[str]]) -> list[float]:
        document_frequencies: Counter[str] = Counter()
        term_frequencies = [Counter(tokens) for tokens in documents]
        for tokens in documents:
            document_frequencies.update(set(tokens))
        count = len(documents)
        average_length = sum(len(tokens) for tokens in documents) / max(count, 1)
        scores = []
        k1, b = 1.5, 0.75
        for frequencies, tokens in zip(term_frequencies, documents):
            score = 0.0
            length = len(tokens)
            for term in query_tokens:
                tf = frequencies.get(term, 0)
                df = document_frequencies.get(term, 0)
                if not tf or not df:
                    continue
                idf = math.log(1.0 + (count - df + 0.5) / (df + 0.5))
                denominator = tf + k1 * (
                    1.0 - b + b * length / max(average_length, 1.0)
                )
                score += idf * (tf * (k1 + 1.0)) / denominator
            scores.append(score)
        return scores

    text_bm25 = bm25_scores(text_documents)
    location_bm25 = bm25_scores(location_documents)
    bm25_scores_combined = [
        text_bm25[index] + float(settings.location_weight) * location_bm25[index]
        for index in range(len(candidates))
    ]

    raw_semantic = [float(item["score"]) for item in candidates]
    low, high = min(raw_semantic), max(raw_semantic)
    if high > low:
        semantic_scores = [
            (value - low) / (high - low) if settings.store_similarity
            else (high - value) / (high - low)
            for value in raw_semantic
        ]
    else:
        semantic_scores = [1.0] * len(candidates)
    max_bm25 = max(bm25_scores_combined, default=0.0)
    lexical_scores = [
        value / max_bm25 if max_bm25 > 0 else 0.0
        for value in bm25_scores_combined
    ]

    ranked = []
    for index, item in enumerate(candidates):
        result = dict(item)
        result["semantic_rank"] = item.get("rank", index + 1)
        result["semantic_score"] = raw_semantic[index]
        result["text_bm25_score"] = round(text_bm25[index], 6)
        result["location_bm25_score"] = round(location_bm25[index], 6)
        result["lexical_score"] = round(lexical_scores[index], 6)
        result["hybrid_score"] = round(
            float(settings.semantic_weight) * semantic_scores[index]
            + (1.0 - float(settings.semantic_weight)) * lexical_scores[index],
            6,
        )
        result["rerank_method"] = "hybrid_bm25"
        ranked.append(result)

    ranked.sort(key=lambda item: (
        -item["hybrid_score"],
        -item["score"] if settings.store_similarity else item["score"],
        item["semantic_rank"],
    ))
    output = ranked[:top_k]
    for rank, item in enumerate(output, start=1):
        item["rank"] = rank
    return output

def retrieve(
    question: str,
    stream: str = "A",
    top_k: int | None = None,
    *,
    backend: RetrievalBackend,
    config: RetrievalConfig | Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Embed a question and retrieve ranked chunks from A or B.

    [] means a successful search found no qualifying evidence. Backend failures
    raise RetrievalError and must not be converted to [] (M4 treats [] as a refusal).
    """
    if not isinstance(question, str) or not question.strip():
        raise InvalidQuestionError("question must be a non-empty string.")
    if not isinstance(stream, str) or stream.upper() not in {"A", "B"}:
        raise InvalidQuestionError("stream must be 'A' or 'B'.")
    stream = stream.upper()
    settings = config if isinstance(config, RetrievalConfig) else RetrievalConfig.from_mapping(config)
    settings.validate()
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise InvalidQuestionError("top_k must be a positive integer.")
        effective_top_k = top_k
    else:
        effective_top_k = settings.top_k
    if effective_top_k > settings.max_top_k:
        raise InvalidQuestionError(
            f"top_k={effective_top_k} exceeds vector_store.max_top_k={settings.max_top_k}."
        )
    candidate_k = effective_top_k
    if settings.rerank_method == "hybrid_bm25":
        candidate_k = max(effective_top_k, settings.candidate_k or effective_top_k)
    if candidate_k > settings.max_top_k:
        raise InvalidQuestionError(
            f"candidate_k={candidate_k} exceeds vector_store.max_top_k={settings.max_top_k}."
        )
    if backend is None or not callable(getattr(backend, "embed_query", None)) or not callable(getattr(backend, "search", None)):
        raise BackendConfigurationError("M2 backend must implement embed_query(text) and search(vector, top_k=, stream=).")

    try:
        query_vector = _vector(backend.embed_query(settings.query_prefix + question.strip()))
    except RetrievalError:
        raise
    except Exception as exc:
        raise BackendError("Question embedding failed.") from exc
    try:
        raw_hits = backend.search(query_vector, top_k=candidate_k, stream=stream)
    except RetrievalError:
        raise
    except Exception as exc:
        raise BackendError("Vector-store search failed.") from exc
    candidates = _normalize_hits(raw_hits, settings, candidate_k, stream)
    if settings.rerank_method == "hybrid_bm25":
        return _hybrid_bm25_rerank(question.strip(), candidates, settings, effective_top_k)
    output = candidates[:effective_top_k]
    for rank, item in enumerate(output, start=1):
        item["rank"] = rank
    return output


def to_generation_chunks(results: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Convert retrieval hits to M4's minimal contract, trimming chunk text."""
    if results is None or isinstance(results, (str, bytes)):
        raise InvalidBackendResultError("results must be a sequence of retrieval objects.")
    output = []
    for index, item in enumerate(results):
        if not isinstance(item, Mapping):
            raise InvalidBackendResultError(f"Result #{index + 1} is not an object.")
        values = (item.get("doc_id"), item.get("chunk_id"), item.get("text"))
        if not all(isinstance(v, str) and v.strip() for v in values):
            raise InvalidBackendResultError(f"Result #{index + 1} is missing M4-required fields.")
        output.append({"doc_id": values[0], "chunk_id": values[1], "text": values[2].strip()})
    return output


def load_project_config(path: str | Path = "config.yaml") -> Mapping[str, Any]:
    try:
        import yaml
    except ImportError:
        raise BackendConfigurationError("Reading config.yaml requires PyYAML: python -m pip install PyYAML") from None
    config_path = Path(path)
    if not config_path.is_file():
        raise BackendConfigurationError(f"Config file not found: {config_path}")
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BackendConfigurationError(f"Could not read {config_path}: {exc}") from exc
    if not isinstance(config, Mapping):
        raise BackendConfigurationError("config.yaml must contain a YAML mapping.")
    return config


def load_backend(factory_path: str, config: Mapping[str, Any]) -> RetrievalBackend:
    module_name, separator, factory_name = factory_path.partition(":")
    if not separator or not module_name or not factory_name:
        raise BackendConfigurationError("Backend must use module:factory notation.")
    try:
        factory = getattr(importlib.import_module(module_name), factory_name)
    except Exception as exc:
        raise BackendConfigurationError(f"Could not load M2 backend factory '{factory_path}'.") from exc
    if not callable(factory):
        raise BackendConfigurationError("Configured M2 backend factory is not callable.")
    try:
        backend = factory(config)
    except Exception as exc:
        raise BackendConfigurationError("M2 backend factory initialization failed.") from exc
    if not callable(getattr(backend, "embed_query", None)) or not callable(getattr(backend, "search", None)):
        raise BackendConfigurationError("M2 factory must return an object with embed_query() and search().")
    return backend


def _index_manifest_summary(project_config: Mapping[str, Any]) -> dict[str, Any] | None:
    """Read the small M2 build record for reproducible M5 result logging."""
    vector_store = project_config.get("vector_store", {}) or {}
    root_value = vector_store.get("root", "artifacts/vector_db")
    root = Path(str(root_value)).expanduser()
    if not root.is_absolute():
        root = Path.cwd() / root
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BackendConfigurationError(
            f"Could not read M2 index manifest: {manifest_path}"
        ) from exc
    strategies = {}
    for strategy, details in (manifest.get("strategies", {}) or {}).items():
        if isinstance(details, Mapping):
            strategies[strategy] = {
                key: details.get(key)
                for key in (
                    "n_chunks", "n_source_records", "n_rejected", "n_failed",
                    "source_sha1", "built_at", "dim",
                )
            }
    return {
        "config_fingerprint": manifest.get("config_fingerprint"),
        "generated_at": manifest.get("generated_at"),
        "demo": bool(manifest.get("demo", False)),
        "embedding": manifest.get("embedding"),
        "score": manifest.get("score"),
        "strategies": strategies,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M3 question embedding and semantic retrieval.")
    parser.add_argument("--stream", choices=("A", "B", "a", "b"), default="A")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--backend", default=os.environ.get("M2_BACKEND_FACTORY"))
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args(argv)
    try:
        if not args.backend:
            raise BackendConfigurationError("M2 backend not supplied. Configure --backend module:factory.")
        project_config = load_project_config(args.config)
        settings = RetrievalConfig.from_mapping(project_config)
        backend = load_backend(args.backend, project_config)
        data_status = "configured_backend"

        started = time.perf_counter()
        try:
            results = retrieve(args.query, args.stream, args.top_k,
                               backend=backend, config=settings)
        finally:
            latency_ms = round((time.perf_counter() - started) * 1000, 3)
            close = getattr(backend, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as close_error:
                    print(f"M3 warning: backend cleanup failed: {close_error}", file=sys.stderr)

        embedding_config = project_config.get("embedding", {}) or {}
        vector_config = project_config.get("vector_store", {}) or {}
        corpus_config = project_config.get("corpus", {}) or {}
        index_manifest = _index_manifest_summary(project_config) if project_config else None
        if index_manifest and index_manifest["demo"]:
            data_status = "synthetic_demo_index"
        elif embedding_config.get("provider") == "hash":
            data_status = "hash_backend_not_semantic"
        payload = {
            "question": args.query,
            "stream": args.stream.upper(),
            "data_status": data_status,
            "latency_ms": latency_ms,
            "corpus": {
                "topic": corpus_config.get("topic"),
                "version": corpus_config.get("version"),
                "language": corpus_config.get("language"),
            },
            "embedding": {
                "provider": embedding_config.get("provider"),
                "model": embedding_config.get("model"),
                "version": embedding_config.get("version"),
                "dimension": embedding_config.get("dimension"),
            },
            "vector_store": {
                "backend": vector_config.get("backend"),
                "root": vector_config.get("root"),
                "collection_A": vector_config.get("collection_A"),
                "collection_B": vector_config.get("collection_B"),
                "metric": vector_config.get("metric"),
                "store_similarity": settings.store_similarity,
            },
            "index_manifest": index_manifest,
            "retrieval": {
                "top_k": args.top_k if args.top_k is not None else settings.top_k,
                "max_top_k": settings.max_top_k,
                "score_threshold": settings.score_threshold,
                "query_prefix": settings.query_prefix,
                "candidate_k": settings.candidate_k or (args.top_k if args.top_k is not None else settings.top_k),
                "rerank_method": settings.rerank_method,
                "semantic_weight": settings.semantic_weight,
            },
            "results": results,
            "generation_chunks": to_generation_chunks(results),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    except RetrievalError as exc:
        print(f"M3 retrieval error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
