"""Offline tests for the M2 pipeline.

Run with pytest (``pytest -q tests``) or directly (``python tests/test_pipeline.py``),
which needs no extra dependency.  Everything uses the deterministic ``hash``
embedder, so no model download and no network access are required.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Config, load_config                       # noqa: E402
from src.embed_index import (Retriever, build, build_retriever,   # noqa: E402
                             search, validate_chunks, verify)
from src.embeddings import HashEmbedder, build_embedder          # noqa: E402
from src.make_demo_chunks import write_demo                      # noqa: E402
from src.make_examples import make_examples                      # noqa: E402
from src.vector_store import (CollectionNotFoundError,           # noqa: E402
                              DimensionMismatchError,
                              UnknownStrategyError, VectorStore)

_PREPARED: Dict[str, object] = {}


def _cfg(tmp: Path, dim: int = 128, strategies=("A", "B")) -> Config:
    return Config.from_dict({
        "corpus": {
            "strategies": list(strategies),
            "chunks_dir": "data/chunks",
            "required_fields": ["chunk_id", "doc_id", "text", "source",
                                "location", "strategy_id"],
            "min_chunk_chars": 20,
        },
        "embedding": {
            "provider": "hash", "hash_dim": dim, "normalize": True,
            "batch_size": 4, "max_length": 512,
            "query_prefix": "", "document_prefix": "",
        },
        "vector_store": {
            "root": "artifacts/vector_db", "metric": "cosine",
            "score_type": "similarity", "default_top_k": 5, "max_top_k": 100,
            "collection_prefix": "t",
        },
        "index": {"cache_dir": "artifacts/cache", "log_dir": "artifacts/logs"},
    }, tmp)


def _prepare() -> Dict[str, object]:
    """Build once and reuse for read-only tests."""
    if "root" in _PREPARED:
        return _PREPARED
    tmp = Path(tempfile.mkdtemp(prefix="m2_test_"))
    write_demo(tmp / "data" / "chunks", {"A": (800, 100), "B": (1600, 100)})
    cfg = _cfg(tmp)
    manifest = build(cfg, demo=True)
    _PREPARED.update({"root": tmp, "cfg": cfg, "manifest": manifest})
    return _PREPARED


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #
def test_shipped_config_parses():
    cfg = load_config(ROOT / "config.yaml")
    assert cfg.get("corpus.strategies") == ["A", "B"]
    assert cfg.get("vector_store.metric") == "cosine"
    assert cfg.get("vector_store.score_type") == "similarity"
    assert len(cfg.fingerprint()) == 16
    # The fingerprint must change when the embedding model changes.
    before = cfg.fingerprint()
    cfg.override("embedding.model", "some/other-model")
    assert cfg.fingerprint() != before


def test_build_counts_match_source():
    state = _prepare()
    cfg, manifest = state["cfg"], state["manifest"]
    store = VectorStore.from_config(cfg)
    for strategy in ("A", "B"):
        n_source = sum(1 for _ in (state["root"] / "data/chunks" / (strategy + ".jsonl"))
                       .open(encoding="utf-8"))
        assert len(store.open(strategy)) == n_source, strategy
        assert manifest["strategies"][strategy]["n_chunks"] == n_source
        assert manifest["strategies"][strategy]["n_rejected"] == 0
        assert manifest["strategies"][strategy]["n_failed"] == 0
    store.close()


def test_rebuild_is_idempotent():
    state = _prepare()
    cfg = _cfg(state["root"])
    store = VectorStore.from_config(cfg)
    before = {s: len(store.open(s)) for s in ("A", "B")}
    store.close()

    manifest = build(cfg)
    store = VectorStore.from_config(cfg)
    after = {s: len(store.open(s)) for s in ("A", "B")}
    store.close()
    assert before == after, (before, after)
    # Second run is served entirely from the embedding cache.
    for strategy in ("A", "B"):
        entry = manifest["strategies"][strategy]
        assert entry["n_cached"] == entry["n_chunks"], entry


def test_search_returns_sorted_hits():
    state = _prepare()
    cfg = state["cfg"]
    embedder = build_embedder(cfg)
    hits = search(cfg, "A", "Peak Tram queue in the afternoon", top_k=5, embedder=embedder)
    assert 1 <= len(hits) <= 5
    assert [h["rank"] for h in hits] == list(range(1, len(hits) + 1))
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0001 <= s <= 1.0001 for s in scores)
    for hit in hits:
        assert hit["strategy_id"] == "A"
        assert hit["score_type"] == "similarity"
        for field in ("chunk_id", "doc_id", "text", "source", "location"):
            assert hit[field] is not None, field


def test_self_retrieval_rank1():
    state = _prepare()
    cfg = state["cfg"]
    store = VectorStore.from_config(cfg)
    for strategy in ("A", "B"):
        index = store.open(strategy)
        vectors = {row["chunk_id"]: row["vector"]
                   for row in index.iter_records(with_vectors=True)}
        for item in index.sample(3, seed=7):
            hits = index.search(vectors[item["chunk_id"]], top_k=1)
            assert hits[0]["chunk_id"] == item["chunk_id"], (strategy, item["chunk_id"])
            assert hits[0]["score"] > 0.999
    store.close()


def test_strategy_isolation():
    state = _prepare()
    cfg = state["cfg"]
    store = VectorStore.from_config(cfg)
    ids_a = {row["chunk_id"] for row in store.open("A").iter_records()}
    ids_b = {row["chunk_id"] for row in store.open("B").iter_records()}
    assert not (ids_a & ids_b)
    hits = store.search("B", np.ones(128, dtype=np.float32), top_k=10)
    assert all(hit["strategy_id"] == "B" for hit in hits)
    assert all(hit["chunk_id"] in ids_b for hit in hits)
    store.close()


def test_dimension_mismatch_raises():
    state = _prepare()
    store = VectorStore.from_config(state["cfg"])
    try:
        store.search("A", np.zeros(7, dtype=np.float32), top_k=3)
    except DimensionMismatchError as exc:
        assert "dim" in str(exc).lower()
    else:  # pragma: no cover
        raise AssertionError("expected DimensionMismatchError")
    store.close()


def test_unknown_strategy_raises():
    state = _prepare()
    store = VectorStore.from_config(state["cfg"])
    try:
        store.search("C", np.zeros(128, dtype=np.float32))
    except UnknownStrategyError as exc:
        assert "C" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected UnknownStrategyError")
    store.close()


def test_missing_collection_raises():
    tmp = Path(tempfile.mkdtemp(prefix="m2_empty_"))
    store = VectorStore(tmp, strategies=["A"])
    try:
        store.open("A")
    except CollectionNotFoundError as exc:
        assert "build" in str(exc).lower()
    else:  # pragma: no cover
        raise AssertionError("expected CollectionNotFoundError")


def test_verify_passes_on_fresh_build():
    state = _prepare()
    results = verify(state["cfg"], embedder=build_embedder(state["cfg"]))
    failed = [item for item in results if not item["ok"]]
    assert not failed, failed


def test_validate_rejects_bad_chunks():
    tmp = Path(tempfile.mkdtemp(prefix="m2_bad_"))
    path = tmp / "A.jsonl"
    rows = [
        {"chunk_id": "ok-1", "doc_id": "d1", "text": "a" * 50, "source": "s",
         "location": "chars 0-50", "strategy_id": "A"},
        {"chunk_id": "short-1", "doc_id": "d1", "text": "too short", "source": "s",
         "location": "chars 0-9", "strategy_id": "A"},
        {"chunk_id": "wrong-strategy", "doc_id": "d1", "text": "b" * 50, "source": "s",
         "location": "chars 0-50", "strategy_id": "B"},
        {"doc_id": "d1", "text": "c" * 50, "source": "s", "location": "chars 0-50"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    records, rejected, _ = validate_chunks(
        path, "A", ["chunk_id", "doc_id", "text", "source", "location", "strategy_id"], 20)
    assert len(records) == 1 and records[0]["chunk_id"] == "ok-1"
    reasons = " ".join(item["reason"] for item in rejected)
    assert "text_too_short" in reasons
    assert "strategy_mismatch" in reasons
    assert "missing_field" in reasons


def test_restart_reloads_same_index():
    """Acceptance: the store must load in a *fresh process* after a build."""
    state = _prepare()
    tmp = state["root"]
    cfg_path = tmp / "config.json"
    cfg_path.write_text(json.dumps(state["cfg"].as_dict()), encoding="utf-8")

    script = (
        "import json, sys\n"
        "sys.path.insert(0, {root!r})\n"
        "from src.config import load_config\n"
        "from src.vector_store import VectorStore\n"
        "cfg = load_config({cfg!r})\n"
        "store = VectorStore.from_config(cfg)\n"
        "print(json.dumps({{s: len(store.open(s)) for s in ('A', 'B')}}))\n"
        "store.close()\n"
    ).format(root=str(ROOT), cfg=str(cfg_path))

    proc = subprocess.run([sys.executable, "-c", script], cwd=str(tmp),
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    counts = json.loads(proc.stdout.strip().splitlines()[-1])
    store = VectorStore.from_config(state["cfg"])
    assert counts == {"A": len(store.open("A")), "B": len(store.open("B"))}
    store.close()


def test_retriever_contract_for_m3():
    state = _prepare()
    cfg = state["cfg"]
    with build_retriever(cfg) as retriever:
        assert sorted(retriever.strategies()) == ["A", "B"]
        hits = retriever.search("Where does the Peak Tram start?", "A", top_k=3)
        assert 1 <= len(hits) <= 3
        for hit in hits:
            assert hit["strategy_id"] == "A"
            for field in ("rank", "chunk_id", "doc_id", "text", "source",
                          "location", "score", "score_type"):
                assert field in hit, field
        # keyword-form call used in the task spec must give the same ranking
        qv = retriever.embedder.encode_query("Where does the Peak Tram start?")
        via_query = retriever.store.query(qv, "A", top_k=3)
        assert [h["chunk_id"] for h in via_query] == [h["chunk_id"] for h in hits]


def test_make_examples_writes_ab_results():
    state = _prepare()
    out = state["root"] / "examples" / "retrieval_sample.json"
    payload = make_examples(state["cfg"], out=out)
    assert payload["summary"]["n_queries"] >= 3
    assert set(payload["summary"]["keyword_hits"]) == {"A", "B"}
    assert payload["embedding"]["dim"] == 128
    for row in payload["queries"]:
        assert set(row["strategies"]) == {"A", "B"}
        for strategy, data in row["strategies"].items():
            assert data["hits"], (row["qid"], strategy)
            scores = [h["score"] for h in data["hits"]]
            assert scores == sorted(scores, reverse=True)
    assert json.loads(out.read_text(encoding="utf-8"))["summary"]["n_queries"] >= 3


def test_cli_smoke():
    """`python -m src.embed_index stats/search/doctor` must not crash."""
    import contextlib
    import io

    state = _prepare()
    cfg_path = state["root"] / "config.json"
    if not cfg_path.exists():
        cfg_path.write_text(json.dumps(state["cfg"].as_dict()), encoding="utf-8")
    from src.embed_index import main
    argv_base = ["--config", str(cfg_path)]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        assert main(argv_base + ["stats"]) == 0
        assert main(argv_base + ["search", "-S", "A", "-q", "Peak Tram", "-k", "3"]) == 0
        assert main(argv_base + ["search", "-S", "A", "-q", "Peak Tram", "-k", "2",
                                 "--json"]) == 0
        assert main(argv_base + ["doctor"]) == 0


def test_repo_shared_config_schema():
    """The team config uses dimension/version/store_similarity/collection_A."""
    cfg = Config.from_dict({
        "corpus": {"topic": "Hong Kong tourism", "version": "v1", "language": "en-zh"},
        "chunking": {"strategy_A": {"chunk_size": 800, "overlap": 100},
                     "strategy_B": {"chunk_size": 1600, "overlap": 100}},
        "embedding": {"model": "proxy/model", "version": "main", "dimension": 64,
                      "query_prefix": "query: ", "document_prefix": "passage: ",
                      "normalize": True},
        "vector_store": {"collection_A": "kb_A", "collection_B": "kb_B",
                         "metric": "ip", "store_similarity": True},
        "retrieval": {"top_k": 3},
    }, Path(tempfile.mkdtemp(prefix="m2_repo_cfg_")))

    assert cfg.get("embedding.dim") == 64
    assert cfg.get("embedding.revision") == "main"
    assert cfg.get("vector_store.metric") == "dot"
    assert cfg.get("vector_store.score_type") == "similarity"
    assert cfg.get("vector_store.default_top_k") == 3
    store = VectorStore.from_config(cfg)
    assert store.path_for("A").name == "kb_A.sqlite3"
    assert store.path_for("B").name == "kb_B.sqlite3"


def test_todo_config_is_rejected():
    from src.config import ConfigError
    try:
        Config.from_dict({"embedding": {"provider": "fastembed", "model": "TODO",
                                        "dimension": "TODO"}},
                         Path(tempfile.mkdtemp(prefix="m2_todo_")))
    except ConfigError as exc:
        assert "TODO" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ConfigError for TODO model/dimension")


def test_m2_adapter_speaks_m3_protocol():
    """M3 calls embed_query(text) and search(vector, top_k=, stream=)."""
    state = _prepare()
    from src.m2_adapter import create_backend

    cfg = state["cfg"]
    # A prefix in the config must be applied exactly once: M3 prepends it,
    # the adapter must not.
    cfg.override("embedding.query_prefix", "query: ")
    try:
        raw = json.loads(json.dumps(cfg.as_dict()))
        raw["vector_store"]["root"] = str(state["root"] / "artifacts" / "vector_db")
        backend = create_backend(raw)
        vector = backend.embed_query("Peak Tram")
        assert isinstance(vector, list) and vector
        assert all(isinstance(value, float) for value in vector)
        assert len(vector) == backend.embedder.dim

        same = build_embedder(cfg).encode_query("Peak Tram", add_prefix=False)
        assert max(abs(a - float(b)) for a, b in zip(vector, same)) < 1e-6

        hits = backend.search(vector, top_k=3, stream="A")
        assert 1 <= len(hits) <= 3
        import re
        for hit in hits:
            assert hit["strategy_id"] == "A"
            assert re.fullmatch(r"[A-Za-z0-9_.-]+", hit["doc_id"])
            assert re.fullmatch(r"[A-Za-z0-9_.-]+", hit["chunk_id"])
            assert isinstance(hit["score"], float)
        assert backend.search(vector, top_k=3, stream="B")[0]["strategy_id"] == "B"
        backend.close()
    finally:
        cfg.override("embedding.query_prefix", "")


def test_id_audit_warns_on_unicode():
    """M3/M4 reject non-ASCII IDs; validate must warn before the build."""
    from src.m2_adapter import audit_chunk_ids
    tmp = Path(tempfile.mkdtemp(prefix="m2_ids_"))
    cfg = _cfg(tmp)
    chunk_dir = tmp / "data" / "chunks"
    chunk_dir.mkdir(parents=True)
    (chunk_dir / "A.jsonl").write_text(json.dumps({
        "chunk_id": "香港-A-001", "doc_id": "香港-01", "text": "x" * 40,
        "source": "s", "location": "chars 0-40", "strategy_id": "A",
    }, ensure_ascii=False), encoding="utf-8")
    warnings = audit_chunk_ids(cfg, chunks_dir=chunk_dir)
    assert len(warnings) == 2, warnings
    assert all("will be rejected by M3/M4" in item for item in warnings)


# --------------------------------------------------------------------------- #
# dependency-free runner
# --------------------------------------------------------------------------- #
def main() -> int:
    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith("test_") and callable(obj)]
    failures = 0
    for name, func in tests:
        try:
            func()
            print("PASS  {}".format(name))
        except Exception:  # noqa: BLE001
            failures += 1
            print("FAIL  {}".format(name))
            traceback.print_exc()
    print("\n{}/{} tests passed".format(len(tests) - failures, len(tests)))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
