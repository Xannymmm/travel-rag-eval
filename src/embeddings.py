"""Embedding backends for the M2 module.

Three interchangeable providers:

``sentence_transformers``
    Local open-source model (default: BAAI/bge-m3). Best quality; needs
    ``pip install sentence-transformers`` and a model download.
``openai``
    Any OpenAI-compatible ``/embeddings`` endpoint. No GPU needed. The key is
    read from the environment variable named in ``embedding.api_key_env``.
``hash``
    Deterministic feature hashing over character/word n-grams. **Not semantic**
    — it exists so the whole pipeline (build / verify / search / tests) can run
    offline, before M1's corpus or a model is available.

Document and query text go through *different* prefixes (``document_prefix`` /
``query_prefix``).  Models such as ``intfloat/multilingual-e5-*`` require them;
bge-m3 does not.  ``document_text()`` / ``query_text()`` are the single place
where prefixing happens, and the embedding cache keys on their output, so the
same string can never be embedded two different ways.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

LOGGER = logging.getLogger("m2.embeddings")


class EmbeddingError(RuntimeError):
    """Raised when the embedding backend cannot be built or called."""


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation; zero rows are left untouched."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr if norm == 0.0 else (arr / norm).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (arr / norms).astype(np.float32)


def retry_call(fn, attempts: int = 3, base_delay: float = 0.5, what: str = "call"):
    """Call ``fn`` with exponential backoff; re-raise the last error."""
    last: Optional[BaseException] = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - backend-specific errors
            last = exc
            LOGGER.warning("%s failed (attempt %d/%d): %s", what, attempt, attempts, exc)
            if attempt < attempts:
                time.sleep(base_delay * (2 ** (attempt - 1)))
    assert last is not None
    raise last


# --------------------------------------------------------------------------- #
# base class
# --------------------------------------------------------------------------- #
class BaseEmbedder:
    provider = "base"
    model_name = ""

    def __init__(self, dim: int, normalize: bool = True,
                 query_prefix: str = "", document_prefix: str = ""):
        self._dim = int(dim)
        self.normalize = bool(normalize)
        self.query_prefix = query_prefix or ""
        self.document_prefix = document_prefix or ""
        self.max_length: Optional[int] = None

    # -- identity -----------------------------------------------------------
    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_id(self) -> str:
        return "{}:{}@d{}".format(self.provider, self.model_name, self._dim)

    # -- text preparation ---------------------------------------------------
    def document_text(self, text: str) -> str:
        return self.document_prefix + text

    def query_text(self, text: str) -> str:
        return self.query_prefix + text

    # -- backend hooks ------------------------------------------------------
    def encode_raw(self, texts: Sequence[str], batch_size: Optional[int] = None) -> np.ndarray:
        raise NotImplementedError

    def count_tokens(self, text: str) -> Optional[int]:
        """Token count before truncation, or None when unknown."""
        return None

    # -- public API ---------------------------------------------------------
    def encode_documents(self, texts: Sequence[str],
                         batch_size: Optional[int] = None) -> np.ndarray:
        prepared = [self.document_text(t) for t in texts]
        if not prepared:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self.encode_raw(prepared, batch_size=batch_size)
        vecs = np.asarray(vecs, dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        if vecs.shape[1] != self.dim:
            raise EmbeddingError(
                "backend returned dim {} but embedder is configured for {}".format(
                    vecs.shape[1], self.dim)
            )
        return l2_normalize(vecs) if self.normalize else vecs

    def encode_query(self, text: str, add_prefix: bool = True) -> np.ndarray:
        """Embed one question.

        ``add_prefix=False`` is for callers that already applied the model's
        query prefix themselves (M3's ``retrieve()`` does exactly that), so the
        prefix is never applied twice.
        """
        prepared = self.query_text(text) if add_prefix else text
        vec = self.encode_raw([prepared])
        vec = np.asarray(vec, dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.dim:
            raise EmbeddingError(
                "query vector dim {} != index dim {}".format(vec.shape[0], self.dim)
            )
        return l2_normalize(vec) if self.normalize else vec


# --------------------------------------------------------------------------- #
# provider: hash (offline, deterministic, NOT semantic)
# --------------------------------------------------------------------------- #
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]")


def _hash_tokens(text: str) -> List[str]:
    lowered = text.lower()
    unigrams = _TOKEN_RE.findall(lowered)
    bigrams = [a + b for a, b in zip(unigrams, unigrams[1:])]
    trigrams = [a + b + c for a, b, c in zip(unigrams, unigrams[1:], unigrams[2:])]
    return unigrams + bigrams + trigrams


class HashEmbedder(BaseEmbedder):
    """Feature-hashing embedder used for smoke tests and CI only."""

    provider = "hash"
    model_name = "char-ngram-v1"

    def __init__(self, dim: int = 256, normalize: bool = True,
                 query_prefix: str = "", document_prefix: str = ""):
        super().__init__(dim, normalize, query_prefix, document_prefix)
        self.model_name = "char-ngram-v1"

    def encode_raw(self, texts: Sequence[str], batch_size: Optional[int] = None) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts = Counter(_hash_tokens(text))
            for token, count in counts.items():
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                index = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                out[row, index] += sign * (1.0 + math.log(count))
        return out


# --------------------------------------------------------------------------- #
# provider: sentence-transformers
# --------------------------------------------------------------------------- #
class SentenceTransformerEmbedder(BaseEmbedder):
    provider = "sentence_transformers"

    def __init__(self, model: str, dim: Optional[int] = None, revision: Optional[str] = None,
                 normalize: bool = True, max_length: Optional[int] = None,
                 device: Optional[str] = None, batch_size: int = 32,
                 query_prefix: str = "", document_prefix: str = ""):
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise EmbeddingError(
                "sentence-transformers is not installed.\n"
                "  pip install sentence-transformers\n"
                "or run an offline smoke test with:  --backend hash"
            ) from exc

        kwargs: Dict[str, Any] = {}
        if revision:
            kwargs["revision"] = revision
        if device:
            kwargs["device"] = device
        LOGGER.info("loading SentenceTransformer %s (revision=%s, device=%s)",
                    model, revision or "default", device or "auto")
        self._model = SentenceTransformer(model, **kwargs)
        self.model_name = model
        self.batch_size = int(batch_size)
        if max_length:
            self._model.max_seq_length = int(max_length)

        detected = int(self._model.get_sentence_embedding_dimension())
        if dim is not None and int(dim) != detected:
            raise EmbeddingError(
                "embedding.dim={} does not match model output dim {} for {}. "
                "Fix config.yaml before building the index.".format(dim, detected, model)
            )
        super().__init__(detected, normalize, query_prefix, document_prefix)
        self.max_length = int(self._model.max_seq_length)

    def encode_raw(self, texts: Sequence[str], batch_size: Optional[int] = None) -> np.ndarray:
        vecs = self._model.encode(
            list(texts),
            batch_size=batch_size or self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,   # normalisation is applied once, in the base class
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def count_tokens(self, text: str) -> Optional[int]:
        try:
            tokenizer = self._model.tokenizer
            return len(tokenizer(text, add_special_tokens=False)["input_ids"])
        except Exception:  # noqa: BLE001 - tokenizer API differs across versions
            return None


# --------------------------------------------------------------------------- #
# provider: OpenAI-compatible /embeddings
# --------------------------------------------------------------------------- #
class OpenAIEmbedder(BaseEmbedder):
    provider = "openai"

    def __init__(self, model: str, api_base: str, api_key_env: str, dim: Optional[int] = None,
                 normalize: bool = True, timeout: int = 60, max_retries: int = 5,
                 batch_size: int = 32, query_prefix: str = "", document_prefix: str = ""):
        key = os.environ.get(api_key_env, "")
        if not key:
            raise EmbeddingError(
                "environment variable '{}' is empty; set it before building/searching.\n"
                "  PowerShell:  $env:{} = 'sk-...'".format(api_key_env, api_key_env)
            )
        self._api_key = key
        self._api_base = api_base.rstrip("/")
        self.model_name = model
        self.timeout = int(timeout)
        self.max_retries = int(max_retries)
        self.batch_size = int(batch_size)
        super().__init__(int(dim) if dim else 0, normalize, query_prefix, document_prefix)
        self._dim = int(dim) if dim else self._probe_dim()

    def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        request = urllib.request.Request(
            self._api_base + "/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + self._api_key,
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _probe_dim(self) -> int:
        data = retry_call(lambda: self._post({"model": self.model_name, "input": ["dim probe"]}),
                          attempts=self.max_retries, what="dim probe")
        return len(data["data"][0]["embedding"])

    def encode_raw(self, texts: Sequence[str], batch_size: Optional[int] = None) -> np.ndarray:
        out: List[List[float]] = []
        size = batch_size or self.batch_size
        for start in range(0, len(texts), size):
            batch = list(texts[start:start + size])

            def call(batch=batch):
                return self._post({"model": self.model_name, "input": batch})

            data = retry_call(call, attempts=self.max_retries, what="embeddings request")
            items = sorted(data["data"], key=lambda item: item.get("index", 0))
            if len(items) != len(batch):
                raise EmbeddingError(
                    "API returned {} vectors for {} inputs".format(len(items), len(batch))
                )
            out.extend(item["embedding"] for item in items)
        return np.asarray(out, dtype=np.float32)


# --------------------------------------------------------------------------- #
# provider: fastembed (ONNX runtime, no PyTorch)
# --------------------------------------------------------------------------- #
class FastEmbedEmbedder(BaseEmbedder):
    """ONNX-based backend: same models as sentence-transformers, ~10x smaller install.

    ``pip install fastembed`` pulls onnxruntime and tokenizers but not torch,
    which is the quickest route on a CPU-only laptop.  Models are downloaded on
    first use into ``embedding.cache_dir`` (or fastembed's default cache).
    """

    provider = "fastembed"

    def __init__(self, model: str, dim: Optional[int] = None, normalize: bool = True,
                 max_length: Optional[int] = None, device: Optional[str] = None,
                 batch_size: int = 32, query_prefix: str = "",
                 document_prefix: str = "", cache_dir: Optional[str] = None):
        try:
            from fastembed import TextEmbedding  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise EmbeddingError(
                "fastembed is not installed.\n"
                "  pip install fastembed\n"
                "or run an offline smoke test with:  --backend hash"
            ) from exc

        kwargs: Dict[str, Any] = {}
        if cache_dir:
            kwargs["cache_dir"] = str(cache_dir)
        if device:
            kwargs["device"] = device
        LOGGER.info("loading fastembed model %s (cache_dir=%s)",
                    model, cache_dir or "default")
        self._model = TextEmbedding(model_name=model, **kwargs)
        self.model_name = model
        self.batch_size = int(batch_size)
        self.max_length = int(max_length) if max_length else None
        if max_length:
            LOGGER.warning("fastembed ignores embedding.max_length; the ONNX graph "
                           "uses the model's fixed context")

        detected = int(self._probe_dim())
        if dim is not None and int(dim) != detected:
            raise EmbeddingError(
                "embedding.dim={} does not match model output dim {} for {}. "
                "Fix config.yaml before building the index.".format(dim, detected, model)
            )
        super().__init__(detected, normalize, query_prefix, document_prefix)
        self.max_length = None   # unknown/not enforced by this backend

    def _probe_dim(self) -> int:
        vector = next(iter(self._model.embed(["dim probe"])))
        return int(np.asarray(vector).reshape(-1).shape[0])

    def encode_raw(self, texts: Sequence[str], batch_size: Optional[int] = None) -> np.ndarray:
        vectors = list(self._model.embed(list(texts),
                                         batch_size=batch_size or self.batch_size))
        return np.asarray(vectors, dtype=np.float32)


# --------------------------------------------------------------------------- #
# embedding cache (shared by strategy A and B)
# --------------------------------------------------------------------------- #
class EmbeddingCache:
    """SQLite cache: identical text is never embedded twice.

    Keyed on the *prefixed* text plus the model id, so switching models or
    prefixes never returns a stale vector.
    """

    def __init__(self, path: Path, model_id: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.model_id = model_id
        self._conn = sqlite3.connect(str(self.path))
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS cache ("
            " key TEXT PRIMARY KEY, model_id TEXT NOT NULL,"
            " dim INTEGER NOT NULL, vector BLOB NOT NULL,"
            " created_at TEXT NOT NULL)"
        )
        self._conn.commit()

    @staticmethod
    def key_for(model_id: str, text: str) -> str:
        return hashlib.sha1((model_id + "\x1f" + text).encode("utf-8")).hexdigest()

    def get_many(self, texts: Sequence[str]) -> Dict[str, np.ndarray]:
        keys = [self.key_for(self.model_id, text) for text in texts]
        found: Dict[str, np.ndarray] = {}
        for start in range(0, len(keys), 500):
            batch = keys[start:start + 500]
            placeholders = ",".join("?" * len(batch))
            rows = self._conn.execute(
                "SELECT key, vector FROM cache WHERE key IN ({})".format(placeholders), batch
            ).fetchall()
            for key, blob in rows:
                found[key] = np.frombuffer(blob, dtype="<f4").astype(np.float32)
        return found

    def put_many(self, items: Iterable[tuple]) -> None:
        """items: iterable of (text, vector)."""
        rows = []
        for text, vector in items:
            rows.append((
                self.key_for(self.model_id, text),
                self.model_id,
                int(len(vector)),
                np.asarray(vector, dtype="<f4").tobytes(),
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            ))
        if not rows:
            return
        with self._conn:
            self._conn.executemany(
                "INSERT OR REPLACE INTO cache (key, model_id, dim, vector, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                rows,
            )

    def close(self) -> None:
        self._conn.close()


# --------------------------------------------------------------------------- #
# factory
# --------------------------------------------------------------------------- #
def build_embedder(cfg, provider: Optional[str] = None) -> BaseEmbedder:
    """Build the embedder described by ``cfg`` (optionally overriding provider)."""
    provider = provider or cfg.get("embedding.provider", "sentence_transformers")
    common = dict(
        normalize=bool(cfg.get("embedding.normalize", True)),
        query_prefix=cfg.get("embedding.query_prefix", "") or "",
        document_prefix=cfg.get("embedding.document_prefix", "") or "",
    )

    if provider == "hash":
        embedder = HashEmbedder(dim=int(cfg.get("embedding.hash_dim", 256)), **common)
        LOGGER.warning(
            "using the 'hash' embedder: results are lexical, NOT semantic. "
            "For smoke tests only."
        )
        return embedder

    if provider == "sentence_transformers":
        return SentenceTransformerEmbedder(
            model=cfg.require("embedding.model"),
            dim=cfg.get("embedding.dim"),
            revision=cfg.get("embedding.revision"),
            max_length=cfg.get("embedding.max_length"),
            device=cfg.get("embedding.device"),
            batch_size=int(cfg.get("embedding.batch_size", 32)),
            **common,
        )

    if provider == "openai":
        return OpenAIEmbedder(
            model=cfg.require("embedding.model"),
            api_base=cfg.require("embedding.api_base"),
            api_key_env=cfg.require("embedding.api_key_env"),
            dim=cfg.get("embedding.dim"),
            timeout=int(cfg.get("embedding.api_timeout_s", 60)),
            max_retries=int(cfg.get("embedding.api_max_retries", 5)),
            batch_size=int(cfg.get("embedding.batch_size", 32)),
            **common,
        )

    if provider == "fastembed":
        cache_dir = cfg.path("embedding.cache_dir")
        return FastEmbedEmbedder(
            model=cfg.require("embedding.model"),
            dim=cfg.get("embedding.dim"),
            max_length=cfg.get("embedding.max_length"),
            device=cfg.get("embedding.device"),
            batch_size=int(cfg.get("embedding.batch_size", 32)),
            cache_dir=str(cache_dir) if cache_dir else None,
            **common,
        )

    raise EmbeddingError("unknown embedding provider: {!r}".format(provider))
