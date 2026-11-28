"""Thin adapter from M2's store to M3's backend protocol.

M3's ``src/retrieval.py`` does not import M2 internals.  It expects a factory
named ``module:function`` that receives the parsed ``config.yaml`` mapping and
returns an object with exactly two methods::

    from src.m2_adapter import create_backend
    backend = create_backend(config)              # config = yaml.safe_load(...)
    vector  = backend.embed_query(question)       # list[float]
    hits    = backend.search(vector, top_k=5, stream="A")

CLI wiring (M3 owns the command, M2 owns the factory)::

    python -m src.retrieval \
      --backend src.m2_adapter:create_backend \
      --stream A \
      --query "Where does the Peak Tram start?"

Contract notes (agreed with M3's docs/retrieval.md):

* ``embed_query()`` does **not** apply ``embedding.query_prefix`` — M3 prepends
  the configured prefix itself.  Applying it in both places would embed
  ``"query: query: ..."`` and silently degrade every result.
* ``search()`` takes ``(query_vector, top_k=, stream=)``; ``stream`` is what M2
  calls ``strategy_id``.  Unknown streams raise, they never fall back.
* Hits contain ``doc_id``, ``chunk_id``, ``text``, ``score`` and optionally
  ``source``, ``location``, ``strategy_id``.  Scores are finite floats; with
  ``store_similarity: true`` larger is closer.
* ``[]`` means "the index is empty / nothing qualified"; a broken index raises.
  M3 keeps those two cases distinct, and so do we.
* IDs must match ``[A-Za-z0-9_.-]+`` (M3/M4 validator).  M2 does not rewrite
  M1's IDs; ``validate`` warns when a chunk_id would be rejected downstream.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from src.config import Config, ConfigError, load_config
from src.embeddings import BaseEmbedder, build_embedder
from src.vector_store import VectorStore

_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


class M2Backend:
    """The two-method object M3 talks to."""

    def __init__(self, cfg: Config, embedder: Optional[BaseEmbedder] = None,
                 backend: Optional[str] = None):
        self.cfg = cfg
        self.embedder = embedder or build_embedder(cfg, backend)
        self.store = VectorStore.from_config(cfg)
        self._check_index_compatibility()

    # ------------------------------------------------------------------ setup
    def _check_index_compatibility(self) -> None:
        for strategy in self.store.available():
            index = self.store.open(strategy)
            if index.dim is not None and index.dim != self.embedder.dim:
                raise ConfigError(
                    "index {!r} has dim {} but embedding model {!r} produces {}. "
                    "Rebuild with: python -m src.embed_index build".format(
                        strategy, index.dim, self.embedder.model_id, self.embedder.dim))
            if index.model_id and index.model_id != self.embedder.model_id:
                raise ConfigError(
                    "index {!r} was built with {!r} but the configured embedder "
                    "is {!r}. Question and document vectors would be "
                    "incomparable; rebuild the index.".format(
                        strategy, index.model_id, self.embedder.model_id))

    # ------------------------------------------------------------- M3 protocol
    def embed_query(self, text: str) -> List[float]:
        if not isinstance(text, str):
            raise TypeError("embed_query expects a string")
        vector = self.embedder.encode_query(text, add_prefix=False)
        return [float(value) for value in vector]

    def search(self, query_vector: Sequence[float], *, top_k: int,
               stream: str) -> List[Dict[str, Any]]:
        strategy = str(stream or "").upper()
        if strategy not in (self.store.strategies or ["A", "B"]):
            raise ValueError(
                "stream must be one of {}; got {!r}".format(
                    self.store.strategies or ["A", "B"], stream))
        return self.store.search(strategy, query_vector, top_k=top_k)

    # ------------------------------------------------------------------ extras
    def strategies(self) -> List[str]:
        return self.store.available()

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "M2Backend":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


# --------------------------------------------------------------------------- #
# factory used by M3's --backend flag
# --------------------------------------------------------------------------- #
def _as_config(config: "Config | Mapping[str, Any] | str | Path | None") -> Config:
    if isinstance(config, Config):
        return config
    if config is None:
        return load_config("config.yaml")
    if isinstance(config, (str, Path)):
        return load_config(config)
    if isinstance(config, Mapping):
        return Config.from_dict(dict(config), Path.cwd())
    raise ConfigError("create_backend expects a config mapping or path, got {!r}".format(
        type(config).__name__))


def create_backend(config: "Config | Mapping[str, Any] | str | Path | None" = None,
                   backend: Optional[str] = None) -> M2Backend:
    """Factory for M3: ``--backend src.m2_adapter:create_backend``.

    ``config`` is the mapping M3 already parsed from ``config.yaml``.  Passing
    a path or nothing also works for manual tests.
    """
    return M2Backend(_as_config(config), backend=backend)


# --------------------------------------------------------------------------- #
# optional self-check: does M1's output satisfy M3/M4's ID validator?
# --------------------------------------------------------------------------- #
def audit_chunk_ids(cfg: Config, chunks_dir=None) -> List[str]:
    """Return human-readable ID warnings for the chunk files M2 will ingest."""
    warnings: List[str] = []
    root = Path(chunks_dir) if chunks_dir else cfg.path("corpus.chunks_dir")
    for strategy in cfg.get("corpus.strategies") or []:
        path = Path(root) / "{}.jsonl".format(strategy)
        if not path.exists():
            continue
        import json
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                for field in ("doc_id", "chunk_id"):
                    value = item.get(field)
                    if not isinstance(value, str) or not _ID.fullmatch(value):
                        warnings.append(
                            "{}:{} {}={!r} will be rejected by M3/M4 "
                            "(allowed: letters, digits, '_', '.', '-')".format(
                                path.name, line_no, field, value))
    return warnings


if __name__ == "__main__":  # pragma: no cover - manual check
    import json
    import sys
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
    with create_backend(cfg) as client:
        print("strategies:", client.strategies())
        print("dimension :", client.embedder.dim, "model:", client.embedder.model_id)
        hits = client.search(client.embed_query("Victoria Peak"), top_k=3, stream="A")
        print(json.dumps(hits, indent=2, ensure_ascii=False)[:1200])
