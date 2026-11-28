"""Write an M2-side A/B retrieval sample to ``examples/``.

This is the evidence M2 hands to M3: at least three questions, each searched
against both strategies, with the configuration and the raw scores.  M3 owns
``examples/retrieval_sample.json`` and will re-run these through its own
``retrieve()`` wrapper; this file is the raw store-side output that proves the
index works, and is the input for that step.

    python -m src.make_examples                 # uses config.yaml + real index
    python -m src.make_examples --demo --backend hash

The ``expects_keywords`` list is a *smoke test*, not gold evidence: a question
counts as a keyword hit when any of its keywords appears in one of the top-k
texts.  M5's Hit@k against hand-annotated evidence is the official metric and
lives in ``src/evaluate.py``; do not quote this number as retrieval accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

if __package__ in (None, ""):  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ConfigError, load_config
from src.embed_index import Retriever, _apply_demo, build_retriever
from src.embeddings import EmbeddingError

DEFAULT_QUERIES: List[Dict[str, Any]] = [
    {
        "qid": "q1",
        "question": "How long does the Peak Tram take and where does it start?",
        "expects_keywords": ["Peak Tram", "Garden Road"],
    },
    {
        "qid": "q2",
        "question": "Can I pay for the Star Ferry with an Octopus card?",
        "expects_keywords": ["Octopus", "Star Ferry"],
    },
    {
        "qid": "q3",
        "question": "What happens to ferry services when typhoon signal eight is hoisted?",
        "expects_keywords": ["typhoon", "signal eight", "suspended"],
    },
    {
        "qid": "q4",
        "question": "Which museums are free and when are they closed?",
        "expects_keywords": ["museum", "admission"],
    },
    {
        "qid": "q5",
        "question": "Where can I find halal or vegetarian food?",
        "expects_keywords": ["halal", "vegetarian"],
    },
]


def _keyword_hit(hits: Sequence[Dict[str, Any]], keywords: Sequence[str]) -> bool:
    blob = " ".join(str(hit.get("text") or "") for hit in hits).lower()
    return any(keyword.lower() in blob for keyword in keywords)


def make_examples(cfg, strategies: Optional[Sequence[str]] = None, top_k: int = 5,
                  queries: Optional[Sequence[Dict[str, Any]]] = None,
                  out: Optional[Path] = None, demo: bool = False,
                  backend: Optional[str] = None,
                  retriever: Optional[Retriever] = None) -> Dict[str, Any]:
    queries = list(queries or DEFAULT_QUERIES)
    strategies = list(strategies or cfg.get("corpus.strategies") or [])
    own = retriever is None
    retriever = retriever or build_retriever(cfg, backend)
    try:
        available = retriever.strategies()
        missing = [s for s in strategies if s not in available]
        if missing:
            raise RuntimeError(
                "no index for strateg{} {} under {}; build it first with: "
                "python -m src.embed_index build".format(
                    "y" if len(missing) == 1 else "ies", missing, retriever.store.root))

        rows: List[Dict[str, Any]] = []
        keyword_hits = {strategy: 0 for strategy in strategies}
        for query in queries:
            entry: Dict[str, Any] = {
                "qid": query.get("qid"),
                "question": query["question"],
                "expects_keywords": list(query.get("expects_keywords") or []),
                "strategies": {},
            }
            for strategy in strategies:
                hits = retriever.search(query["question"], strategy, top_k=top_k)
                hit = _keyword_hit(hits, entry["expects_keywords"])
                keyword_hits[strategy] += int(hit)
                entry["strategies"][strategy] = {
                    "keyword_hit": hit,
                    "n_hits": len(hits),
                    "hits": hits,
                }
            rows.append(entry)

        payload = {
            "generated_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "demo": bool(demo),
            "note": (
                "Hand-off sample for M3. 'keyword_hit' is a keyword presence smoke "
                "test, NOT the official Hit@k metric (that is M5's src/evaluate.py)."
            ),
            "embedding": {
                "provider": retriever.embedder.provider,
                "model": retriever.embedder.model_name,
                "model_id": retriever.embedder.model_id,
                "dim": retriever.embedder.dim,
                "normalized": retriever.embedder.normalize,
                "query_prefix": retriever.embedder.query_prefix,
                "document_prefix": retriever.embedder.document_prefix,
            },
            "score": {
                "metric": retriever.store.metric,
                "type": retriever.store.score_type,
                "sort": "asc" if retriever.store.score_type == "distance" else "desc",
            },
            "top_k": top_k,
            "strategies": strategies,
            "queries": rows,
            "summary": {
                "n_queries": len(rows),
                "keyword_hits": keyword_hits,
            },
        }
        if demo:
            payload["WARNING"] = (
                "Built from data/chunks_demo (synthetic text). Re-run without --demo "
                "once M1 delivers the real corpus; never submit this file as evidence.")
    finally:
        if own:
            retriever.close()

    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def print_summary(payload: Dict[str, Any]) -> None:
    summary = payload["summary"]
    print()
    print("questions:", summary["n_queries"],
          "| keyword hits:",
          " ".join("{}={}".format(k, v) for k, v in summary["keyword_hits"].items()))
    for row in payload["queries"]:
        marks = " ".join(
            "{}:{}".format(strategy, "hit" if data["keyword_hit"] else "miss")
            for strategy, data in row["strategies"].items())
        print("  {:<3} {:<60} {}".format(row["qid"], row["question"][:60], marks))
    if payload.get("demo"):
        print("\n*** DEMO DATA - re-run without --demo once M1 delivers. ***")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out", default="examples/m2_index_sample.json")
    parser.add_argument("--strategies", "-s", nargs="+", default=None)
    parser.add_argument("--top-k", "-k", type=int, default=5)
    parser.add_argument("--backend", default=None,
                        choices=["sentence_transformers", "fastembed", "openai", "hash"])
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print("config error: {}".format(exc), file=sys.stderr)
        return 2

    if args.demo:
        _apply_demo(cfg)

    try:
        payload = make_examples(cfg, strategies=args.strategies, top_k=args.top_k,
                                out=Path(args.out), demo=args.demo,
                                backend=args.backend)
    except (RuntimeError, EmbeddingError, OSError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 1

    print_summary(payload)
    print("\nwrote", Path(args.out))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
