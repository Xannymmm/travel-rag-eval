"""Persistent, per-strategy vector store (SQLite + exact search).

Design
------
* One SQLite file per chunking strategy (``hktour__A.sqlite3``,
  ``hktour__B.sqlite3``).  Physical separation is the strongest guarantee that
  an A query can never return B chunks — the acceptance criterion "结果不混入
  另一套策略".
* Every row keeps the full chunk payload (text, doc_id, source, location) next
  to the vector, so a search hit is immediately citable by M4/M5 without a
  second lookup in M1's files.
* Vectors are stored as little-endian float32 BLOBs and L2-normalised on write
  (when ``normalize: true``), which makes cosine similarity a plain dot product
  and keeps exact search fast for the corpus sizes of this project.
* ``search()`` returns a list of dicts and **never** silently falls back to
  another strategy, another dimension, or an empty index.

Contract for M3
---------------
::

    hits = store.search(strategy_id="A", query_vector=qv, top_k=5)
    # -> [{"rank":1, "chunk_id":..., "doc_id":..., "strategy_id":"A",
    #      "text":..., "source":..., "location":..., "score":0.61,
    #      "score_type":"similarity", ...}, ...]
    # score_type == "similarity" -> higher is better, already sorted desc
    # score_type == "distance"   -> lower  is better, already sorted asc
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

SCHEMA_VERSION = 1
_STRATEGY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
_COLLECTION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

_INSERT_SQL = """
INSERT INTO chunks (chunk_id, doc_id, strategy_id, text, source, location,
                    text_sha1, n_chars, n_tokens, truncated, dim, vector,
                    meta_json, created_at)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(chunk_id) DO UPDATE SET
    doc_id=excluded.doc_id,
    strategy_id=excluded.strategy_id,
    text=excluded.text,
    source=excluded.source,
    location=excluded.location,
    text_sha1=excluded.text_sha1,
    n_chars=excluded.n_chars,
    n_tokens=excluded.n_tokens,
    truncated=excluded.truncated,
    dim=excluded.dim,
    vector=excluded.vector,
    meta_json=excluded.meta_json,
    created_at=excluded.created_at
"""


class VectorStoreError(RuntimeError):
    """Base class for all vector-store errors."""


class UnknownStrategyError(VectorStoreError):
    """strategy_id is not one of the configured/available strategies."""


class CollectionNotFoundError(VectorStoreError):
    """The strategy has not been built yet."""


class DimensionMismatchError(VectorStoreError):
    """Query vector length differs from the indexed dimension."""


class StaleIndexError(VectorStoreError):
    """The index was built with a different model/config than the current one."""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def sha1_file(path: Path) -> str:
    digest = hashlib.sha1()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _pack(vector: Sequence[float]) -> bytes:
    return np.asarray(vector, dtype="<f4").tobytes()


def _unpack(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4").astype(np.float32)


class StrategyIndex:
    """One strategy = one SQLite file."""

    def __init__(self, path: Path, strategy_id: Optional[str] = None, create: bool = False,
                 metric: str = "cosine", score_type: str = "similarity"):
        self.path = Path(path)
        self.metric = metric
        self.score_type = score_type
        self._version = 0
        self._cache: Optional[tuple] = None

        if not create and not self.path.exists():
            raise CollectionNotFoundError(
                "no index file at {}\n"
                "Build it first:  python -m src.embed_index build --strategies {}".format(
                    self.path, strategy_id or "A")
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        if create:
            self._init_schema()
            if strategy_id and not self._meta_get("strategy_id"):
                with self._conn:
                    self._set_meta({"strategy_id": strategy_id})

    # ------------------------------------------------------------------ setup
    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id   TEXT PRIMARY KEY,
                    doc_id     TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    text       TEXT NOT NULL,
                    source     TEXT,
                    location   TEXT,
                    text_sha1  TEXT NOT NULL,
                    n_chars    INTEGER NOT NULL,
                    n_tokens   INTEGER,
                    truncated  INTEGER NOT NULL DEFAULT 0,
                    dim        INTEGER NOT NULL,
                    vector     BLOB NOT NULL,
                    meta_json  TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
                """
            )
            self._set_meta({"schema_version": str(SCHEMA_VERSION)})
            self._conn.commit()

    # ------------------------------------------------------------------- meta
    def _meta_get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def _set_meta(self, mapping: Dict[str, Any]) -> None:
        rows = [(str(k), v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
                for k, v in mapping.items()]
        self._conn.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?)"
            " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            rows,
        )

    def set_meta(self, mapping: Dict[str, Any]) -> None:
        with self._conn:
            self._set_meta(mapping)

    def meta(self) -> Dict[str, str]:
        return {row["key"]: row["value"] for row in self._conn.execute("SELECT key, value FROM meta")}

    @property
    def strategy_id(self) -> Optional[str]:
        return self._meta_get("strategy_id")

    @property
    def dim(self) -> Optional[int]:
        value = self._meta_get("dim")
        return int(value) if value else None

    @property
    def model_id(self) -> Optional[str]:
        return self._meta_get("model_id")

    @property
    def normalized(self) -> bool:
        return self._meta_get("normalized", "0") == "1"

    # ------------------------------------------------------------------ write
    def _to_row(self, record: Dict[str, Any], dim: int) -> tuple:
        vector = np.asarray(record["vector"], dtype=np.float32).reshape(-1)
        if vector.shape[0] != dim:
            raise DimensionMismatchError(
                "chunk {} has vector dim {}, expected {}".format(
                    record.get("chunk_id"), vector.shape[0], dim)
            )
        text = record["text"]
        extras = record.get("meta") or {}
        return (
            str(record["chunk_id"]),
            str(record["doc_id"]),
            str(record.get("strategy_id") or self.strategy_id or ""),
            text,
            None if record.get("source") is None else str(record["source"]),
            None if record.get("location") is None else str(record["location"]),
            record.get("text_sha1") or sha1_text(text),
            int(record.get("n_chars") or len(text)),
            None if record.get("n_tokens") is None else int(record["n_tokens"]),
            1 if record.get("truncated") else 0,
            int(dim),
            _pack(vector),
            json.dumps(extras, ensure_ascii=False) if extras else None,
            _now(),
        )

    def upsert(self, records: Sequence[Dict[str, Any]], model_id: str, dim: int,
               normalized: bool = True, extra_meta: Optional[Dict[str, Any]] = None) -> int:
        rows = [self._to_row(record, dim) for record in records]
        if not rows:
            return 0
        with self._conn:
            self._conn.executemany(_INSERT_SQL, rows)
            self._set_meta({
                "model_id": model_id,
                "dim": dim,
                "metric": self.metric,
                "score_type": self.score_type,
                "normalized": "1" if normalized else "0",
                "updated_at": _now(),
            })
            if extra_meta:
                self._set_meta(extra_meta)
        self._version += 1
        return len(rows)

    def replace_all(self, records: Sequence[Dict[str, Any]], model_id: str, dim: int,
                    normalized: bool = True, extra_meta: Optional[Dict[str, Any]] = None) -> int:
        """Idempotent rebuild: clear then insert, in one transaction."""
        rows = [self._to_row(record, dim) for record in records]
        with self._conn:
            self._conn.execute("DELETE FROM chunks")
            if rows:
                self._conn.executemany(_INSERT_SQL, rows)
            self._set_meta({
                "model_id": model_id,
                "dim": dim,
                "metric": self.metric,
                "score_type": self.score_type,
                "normalized": "1" if normalized else "0",
                "built_at": _now(),
                "updated_at": _now(),
            })
            if extra_meta:
                self._set_meta(extra_meta)
        self._version += 1
        return len(rows)

    def clear(self) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM chunks")
        self._version += 1

    # ------------------------------------------------------------------- read
    def __len__(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def __contains__(self, chunk_id: str) -> bool:
        row = self._conn.execute("SELECT 1 FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        return row is not None

    def get(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def sample(self, n: int, seed: int = 0) -> List[Dict[str, Any]]:
        ids = [row[0] for row in self._conn.execute("SELECT chunk_id FROM chunks")]
        if not ids:
            return []
        picked = random.Random(seed).sample(ids, min(n, len(ids)))
        out = []
        for chunk_id in picked:
            item = self.get(chunk_id)
            if item:
                out.append(item)
        return out

    def iter_records(self, with_vectors: bool = False) -> Iterable[Dict[str, Any]]:
        columns = "*" if with_vectors else (
            "chunk_id, doc_id, strategy_id, text, source, location, text_sha1,"
            " n_chars, n_tokens, truncated, dim"
        )
        for row in self._conn.execute("SELECT {} FROM chunks".format(columns)):
            yield self._row_to_dict(row, with_vectors=with_vectors)

    def _row_to_dict(self, row: sqlite3.Row, with_vectors: bool = False) -> Dict[str, Any]:
        item = {
            "chunk_id": row["chunk_id"],
            "doc_id": row["doc_id"],
            "strategy_id": row["strategy_id"],
            "text": row["text"],
            "source": row["source"],
            "location": row["location"],
            "text_sha1": row["text_sha1"],
            "n_chars": row["n_chars"],
            "n_tokens": row["n_tokens"],
            "truncated": bool(row["truncated"]),
            "dim": row["dim"],
        }
        if with_vectors:
            item["vector"] = _unpack(row["vector"])
        if "meta_json" in row.keys() and row["meta_json"]:
            item["meta"] = json.loads(row["meta_json"])
        return item

    # ----------------------------------------------------------------- search
    def _matrix(self) -> tuple:
        if self._cache is not None:
            return self._cache
        rows = self._conn.execute("SELECT chunk_id, vector, dim FROM chunks").fetchall()
        if not rows:
            self._cache = (np.zeros((0, self.dim or 0), dtype=np.float32), [], {})
            return self._cache
        dims = {row["dim"] for row in rows}
        if len(dims) != 1:
            raise VectorStoreError(
                "index {} contains mixed vector dimensions {}; rebuild it".format(
                    self.path, sorted(dims))
            )
        matrix = np.stack([_unpack(row["vector"]) for row in rows]).astype(np.float32)
        if self.metric == "cosine" and not self.normalized:
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            matrix = matrix / norms
        self._cache = (matrix, [row["chunk_id"] for row in rows], {})
        return self._cache

    def search(self, query_vector: Sequence[float], top_k: int = 5) -> List[Dict[str, Any]]:
        if top_k <= 0:
            return []
        matrix, ids, _ = self._matrix()
        if not ids:
            return []
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if query.shape[0] != matrix.shape[1]:
            raise DimensionMismatchError(
                "query vector dim {} != index dim {} for strategy {!r} (model {}).\n"
                "The query must be embedded with the SAME model/config as the documents: "
                "src.embeddings.build_embedder(config).encode_query(question)".format(
                    query.shape[0], matrix.shape[1], self.strategy_id, self.model_id)
            )

        if self.metric == "cosine":
            norm = float(np.linalg.norm(query))
            if norm > 0.0:
                query = query / norm
            scores = matrix @ query
        elif self.metric == "dot":
            scores = matrix @ query
        else:  # l2
            scores = np.linalg.norm(matrix - query, axis=1)

        order = np.argsort(scores if self.score_type == "distance" else -scores, kind="stable")
        order = order[:min(int(top_k), len(order))]
        top_ids = [ids[int(index)] for index in order]
        score_by_id = {ids[int(index)]: float(scores[int(index)]) for index in order}

        placeholders = ",".join("?" * len(top_ids))
        rows = self._conn.execute(
            "SELECT chunk_id, doc_id, strategy_id, text, source, location,"
            " n_chars, n_tokens, meta_json FROM chunks WHERE chunk_id IN ({})".format(
                placeholders),
            top_ids,
        ).fetchall()
        by_id = {row["chunk_id"]: row for row in rows}

        hits: List[Dict[str, Any]] = []
        for rank, chunk_id in enumerate(top_ids, start=1):
            row = by_id.get(chunk_id)
            if row is None:  # pragma: no cover - only if the file changed mid-search
                continue
            hit = {
                "rank": rank,
                "chunk_id": row["chunk_id"],
                "doc_id": row["doc_id"],
                "strategy_id": row["strategy_id"],
                "text": row["text"],
                "source": row["source"],
                "location": row["location"],
                "score": round(score_by_id[chunk_id], 6),
                "score_type": self.score_type,
                "metric": self.metric,
                "n_chars": row["n_chars"],
                "n_tokens": row["n_tokens"],
            }
            if row["meta_json"]:
                hit["meta"] = json.loads(row["meta_json"])
            hits.append(hit)
        return hits

    # ------------------------------------------------------------------- misc
    def stats(self) -> Dict[str, Any]:
        row = self._conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT doc_id), AVG(n_chars), MAX(n_chars),"
            " AVG(n_tokens), SUM(truncated) FROM chunks"
        ).fetchone()
        return {
            "strategy_id": self.strategy_id,
            "n_chunks": int(row[0] or 0),
            "n_docs": int(row[1] or 0),
            "avg_chars": round(float(row[2] or 0.0), 1),
            "max_chars": int(row[3] or 0),
            "avg_tokens": round(float(row[4]), 1) if row[4] is not None else None,
            "n_truncated": int(row[5] or 0),
            "dim": self.dim,
            "model_id": self.model_id,
            "metric": self.metric,
            "score_type": self.score_type,
            "normalized": self.normalized,
            "path": str(self.path),
        }

    def close(self) -> None:
        self._conn.close()


class VectorStore:
    """Routes ``strategy_id`` to the matching :class:`StrategyIndex`."""

    def __init__(self, root: "str | Path", strategies: Optional[Sequence[str]] = None,
                 metric: str = "cosine", score_type: str = "similarity",
                 default_top_k: int = 5, max_top_k: int = 100,
                 collection_prefix: str = "",
                 collections: Optional[Dict[str, str]] = None):
        self.root = Path(root)
        self.strategies = list(strategies) if strategies else None
        self.metric = metric
        self.score_type = score_type
        self.default_top_k = int(default_top_k)
        self.max_top_k = int(max_top_k)
        self.collection_prefix = collection_prefix or ""
        self.collections: Dict[str, str] = dict(collections or {})
        self._open: Dict[str, StrategyIndex] = {}

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_config(cls, cfg) -> "VectorStore":
        strategies = list(cfg.get("corpus.strategies") or [])
        # The shared config names collections explicitly (collection_A: kb_A).
        # Fall back to <prefix>__<strategy> when those keys are absent.
        collections: Dict[str, str] = {}
        for strategy in strategies:
            name = cfg.get("vector_store.collection_{}".format(strategy))
            if name:
                collections[strategy] = str(name)
        return cls(
            root=cfg.path("vector_store.root"),
            strategies=strategies or None,
            metric=cfg.get("vector_store.metric", "cosine"),
            score_type=cfg.get("vector_store.score_type", "similarity"),
            default_top_k=int(cfg.get("vector_store.default_top_k", 5)),
            max_top_k=int(cfg.get("vector_store.max_top_k", 100)),
            collection_prefix=cfg.get("vector_store.collection_prefix", "") or "",
            collections=collections,
        )

    def path_for(self, strategy: str) -> Path:
        strategy = str(strategy)
        if not _STRATEGY_RE.match(strategy):
            raise UnknownStrategyError(
                "invalid strategy_id {!r}; allowed characters: letters, digits, '_' and '-'".format(
                    strategy)
            )
        if self.strategies is not None and strategy not in self.strategies:
            raise UnknownStrategyError(
                "unknown strategy_id {!r}; configured strategies are {}".format(
                    strategy, self.strategies)
            )
        explicit = self.collections.get(strategy)
        if explicit:
            if not _COLLECTION_RE.match(explicit):
                raise VectorStoreError(
                    "vector_store.collection_{}={!r} is not a safe collection name"
                    .format(strategy, explicit))
            return self.root / (explicit + ".sqlite3")
        name = "{}{}{}".format(
            self.collection_prefix, "__" if self.collection_prefix else "", strategy
        )
        return self.root / (name + ".sqlite3")

    def exists(self, strategy: str) -> bool:
        return self.path_for(strategy).exists()

    def available(self) -> List[str]:
        """Strategies that actually have an index file."""
        if self.strategies is not None:
            return [s for s in self.strategies if self.exists(s)]
        if self.collections:
            return sorted(s for s, name in self.collections.items()
                          if (self.root / (name + ".sqlite3")).exists())
        return sorted(
            path.stem.split("__")[-1] for path in self.root.glob("*.sqlite3")
        )

    def open(self, strategy: str, create: bool = False) -> StrategyIndex:
        if not create and strategy in self._open:
            return self._open[strategy]
        index = StrategyIndex(
            self.path_for(strategy),
            strategy_id=strategy,
            create=create,
            metric=self.metric,
            score_type=self.score_type,
        )
        self._open[strategy] = index
        return index

    # ----------------------------------------------------------------- search
    def search(self, strategy_id: str, query_vector: Sequence[float],
               top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        k = self.default_top_k if top_k is None else int(top_k)
        if k <= 0:
            raise VectorStoreError("top_k must be a positive integer, got {}".format(k))
        if k > self.max_top_k:
            raise VectorStoreError(
                "top_k={} exceeds vector_store.max_top_k={}".format(k, self.max_top_k)
            )
        return self.open(strategy_id).search(query_vector, top_k=k)

    def query(self, query_vector: Sequence[float], strategy_id: str,
              top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """Alias with the argument order written in the M2 spec.

        ``search(query_vector, strategy_id, top_k)`` is the signature quoted in
        the task split; ``search(strategy_id, query_vector, top_k)`` is the
        implementation.  Both accept keyword arguments, so prefer::

            store.search(strategy_id="A", query_vector=qv, top_k=5)
        """
        return self.search(strategy_id=strategy_id, query_vector=query_vector, top_k=top_k)

    def stats(self) -> List[Dict[str, Any]]:
        return [self.open(strategy).stats() for strategy in self.available()]

    # --------------------------------------------------------------- manifest
    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def manifest(self) -> Dict[str, Any]:
        if not self.manifest_path.exists():
            return {}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def write_manifest(self, payload: Dict[str, Any]) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.manifest_path)
        return self.manifest_path

    def close(self) -> None:
        for index in self._open.values():
            index.close()
        self._open.clear()

    def __enter__(self) -> "VectorStore":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
