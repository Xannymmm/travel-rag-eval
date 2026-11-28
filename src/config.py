"""Configuration loading and validation for the M2 module.

Everything that must stay identical between document vectors and query vectors
lives in ``config.yaml`` and is read through this module.  ``fingerprint()``
hashes exactly those fields so a stale index can be detected after the config
changes.

Usage::

    from src.config import load_config
    cfg = load_config("config.yaml")
    cfg.get("embedding.model")
    cfg.path("vector_store.root")     # absolute Path, relative to config.yaml
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

try:  # PyYAML is in requirements.txt; the error message below is friendlier.
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None


class ConfigError(RuntimeError):
    """Raised when the config file is missing or internally inconsistent."""


def _is_todo(value: Any) -> bool:
    return isinstance(value, str) and value.strip().upper() in {"TODO", ""}


#: Fields that change the meaning of a stored vector.  If any of these change,
#: an existing index is stale and must be rebuilt.
FINGERPRINT_KEYS: List[str] = [
    "embedding.provider",
    "embedding.model",
    "embedding.revision",
    "embedding.dim",
    "embedding.normalize",
    "embedding.max_length",
    "embedding.query_prefix",
    "embedding.document_prefix",
    "embedding.hash_dim",
    "vector_store.metric",
    "vector_store.score_type",
]

_ALLOWED_PROVIDERS = ("sentence_transformers", "fastembed", "openai", "hash")
_ALLOWED_METRICS = ("cosine", "dot", "l2")
_ALLOWED_SCORE_TYPES = ("similarity", "distance")


class Config:
    """Thin wrapper over the parsed YAML with dotted-key access."""

    #: defaults used when the shared config omits an M2 key
    _DEFAULT_REQUIRED_FIELDS = ["chunk_id", "doc_id", "text", "source",
                                "location", "strategy_id"]

    def __init__(self, data: Dict[str, Any], root: Path, source: Path):
        self._data = data or {}
        self.root = Path(root)
        self.source = Path(source)
        self._normalise()

    # ----------------------------------------------------------- key mapping
    def _normalise(self) -> None:
        """Accept both the shared team config and the older standalone one.

        The team ``config.yaml`` uses ``embedding.dimension``, ``embedding.version``,
        ``vector_store.store_similarity`` and ``collection_A/B``; M2's internal code
        uses ``dim``, ``revision``, ``score_type`` and ``root``.  Mapping happens
        once, here, so no other module needs to know both spellings.
        """
        d = self._data

        corpus = d.setdefault("corpus", {})
        if isinstance(corpus.get("strategies"), str):
            corpus["strategies"] = [corpus["strategies"]]
        corpus.setdefault("strategies", ["A", "B"])
        corpus.setdefault("chunks_dir", "data/chunks")
        corpus.setdefault("required_fields", list(self._DEFAULT_REQUIRED_FIELDS))
        corpus.setdefault("min_chunk_chars", 20)

        emb = d.setdefault("embedding", {})
        if emb.get("dim") is None and emb.get("dimension") is not None:
            emb["dim"] = emb["dimension"]
        if emb.get("revision") is None and emb.get("version") is not None:
            emb["revision"] = emb["version"]
        emb.setdefault("provider", "fastembed")
        emb.setdefault("normalize", True)
        emb.setdefault("query_prefix", "")
        emb.setdefault("document_prefix", "")
        emb.setdefault("batch_size", 32)
        emb.setdefault("cache_dir", "artifacts/models")

        store = d.setdefault("vector_store", {})
        metric = str(store.get("metric", "cosine")).lower()
        if metric == "ip":
            metric = "dot"
        store["metric"] = metric
        if "score_type" in store:
            derived = "similarity" if store["score_type"] == "similarity" else "distance"
            if "store_similarity" in store and bool(store["store_similarity"]) != (
                    derived == "similarity"):
                raise ConfigError(
                    "vector_store.store_similarity and score_type disagree; "
                    "set store_similarity: {} or remove score_type".format(
                        derived == "similarity"))
        else:
            store["score_type"] = ("similarity"
                                   if store.get("store_similarity", True) else "distance")
        store.setdefault("root", "artifacts/vector_db")
        store.setdefault("default_top_k", int((d.get("retrieval") or {}).get("top_k") or 5))
        store.setdefault("max_top_k", 100)
        store.setdefault("backend", "sqlite")
        store.setdefault("collection_prefix", "")

        index = d.setdefault("index", {})
        index.setdefault("cache_dir", "artifacts/cache")
        index.setdefault("log_dir", "artifacts/logs")
        index.setdefault("fail_fast_on_missing_field", False)

    # ------------------------------------------------------------------ access
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted: str) -> Any:
        sentinel = object()
        value = self.get(dotted, sentinel)
        if value is sentinel:
            raise ConfigError(f"missing required key '{dotted}' in {self.source}")
        return value

    def path(self, dotted: str, default: Optional[str] = None) -> Optional[Path]:
        """Return an absolute path; relative values are resolved against config.yaml."""
        raw = self.get(dotted, default)
        if raw is None:
            return None
        p = Path(str(raw)).expanduser()
        return p if p.is_absolute() else (self.root / p)

    def as_dict(self) -> Dict[str, Any]:
        return self._data

    def override(self, dotted: str, value: Any) -> None:
        """Set a dotted key (used by CLI flags such as ``--demo``)."""
        node = self._data
        parts = dotted.split(".")
        for part in parts[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        node[parts[-1]] = value

    # --------------------------------------------------------------- identity
    @property
    def embedder_id(self) -> str:
        return "{}:{}@{}".format(
            self.get("embedding.provider", "sentence_transformers"),
            self.get("embedding.model", ""),
            self.get("embedding.revision", "") or "",
        )

    def fingerprint(self) -> str:
        payload = {key: self.get(key) for key in FINGERPRINT_KEYS}
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    # ------------------------------------------------------------------ ctor
    @classmethod
    def from_dict(cls, data: Dict[str, Any], root: Path) -> "Config":
        cfg = cls(data, root, Path(root) / "<memory>")
        cfg.validate()
        return cfg

    def validate(self) -> None:
        strategies = self.get("corpus.strategies")
        if not isinstance(strategies, list) or not strategies:
            raise ConfigError("corpus.strategies must be a non-empty list, e.g. ['A', 'B']")
        if len(set(strategies)) != len(strategies):
            raise ConfigError("corpus.strategies contains duplicates")

        provider = self.get("embedding.provider", "sentence_transformers")
        if provider not in _ALLOWED_PROVIDERS:
            raise ConfigError(
                "embedding.provider must be one of {}, got {!r}".format(
                    list(_ALLOWED_PROVIDERS), provider
                )
            )
        if provider in ("sentence_transformers", "fastembed", "openai"):
            model = self.get("embedding.model")
            if not model or _is_todo(model):
                raise ConfigError(
                    "embedding.model is still TODO. M2 must set the shared "
                    "config.yaml value before anyone builds an index; see "
                    "docs/vector_store.md §2 for the chosen model.")
        if provider == "openai":
            if not self.get("embedding.api_base"):
                raise ConfigError("embedding.api_base is required for provider 'openai'")
            if not self.get("embedding.api_key_env"):
                raise ConfigError("embedding.api_key_env is required for provider 'openai'")

        dim = self.get("embedding.dim")
        if _is_todo(dim):
            raise ConfigError(
                "embedding.dimension is still TODO; set it to the embedding "
                "model's output size (the error from a wrong value lists the "
                "real one).")
        if dim is not None and (isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0):
            raise ConfigError("embedding.dim must be a positive integer or null")

        metric = self.get("vector_store.metric", "cosine")
        if metric not in _ALLOWED_METRICS:
            raise ConfigError(
                "vector_store.metric must be one of {}, got {!r}".format(
                    list(_ALLOWED_METRICS), metric
                )
            )
        score_type = self.get("vector_store.score_type", "similarity")
        if score_type not in _ALLOWED_SCORE_TYPES:
            raise ConfigError(
                "vector_store.score_type must be one of {}, got {!r}".format(
                    list(_ALLOWED_SCORE_TYPES), score_type
                )
            )
        if metric == "l2" and score_type != "distance":
            raise ConfigError("metric 'l2' must use score_type 'distance'")
        if metric in ("cosine", "dot") and score_type != "similarity":
            raise ConfigError("metric '{}' must use score_type 'similarity'".format(metric))

        top_k = self.get("vector_store.default_top_k", 5)
        if not isinstance(top_k, int) or top_k <= 0:
            raise ConfigError("vector_store.default_top_k must be a positive integer")
        max_k = self.get("vector_store.max_top_k", 100)
        if not isinstance(max_k, int) or max_k < top_k:
            raise ConfigError("vector_store.max_top_k must be an integer >= default_top_k")


def load_config(path: "str | Path" = "config.yaml") -> Config:
    """Load and validate ``config.yaml`` (or ``config.json``)."""
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = Path.cwd() / p
    p = p.resolve()
    if not p.exists():
        raise ConfigError(
            "config file not found: {}\n"
            "Run commands from the project root, or pass --config <path>.".format(p)
        )

    # utf-8-sig: tolerate a BOM written by Windows editors / PowerShell
    text = p.read_text(encoding="utf-8-sig")
    if p.suffix.lower() in (".yaml", ".yml"):
        if yaml is None:
            raise ConfigError("PyYAML is not installed. Run: pip install pyyaml")
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)

    if not isinstance(data, dict):
        raise ConfigError("top level of {} must be a mapping".format(p))

    cfg = Config(data, p.parent, p)
    cfg.validate()
    return cfg
