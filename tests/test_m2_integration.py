"""M3↔M2 integration tests using M2's deterministic synthetic hash backend.

These tests exercise the real M2 adapter, SQLite vector store and M3 retrieval
code together. The tiny fixture is synthetic: this is interface/integration
evidence, not semantic-quality or project-corpus evidence.
"""
from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import yaml

from src.config import Config
from src.embed_index import build
from src.retrieval import load_backend, main, retrieve, to_generation_chunks


class M2IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="m3_m2_integration_"))
        self.chunks_dir = self.root / "data" / "chunks"
        self.chunks_dir.mkdir(parents=True)

        self.config_data = {
            "corpus": {
                "strategies": ["A", "B"],
                "chunks_dir": "data/chunks",
                "required_fields": [
                    "chunk_id", "doc_id", "text", "source", "location", "strategy_id"
                ],
                "min_chunk_chars": 20,
            },
            "embedding": {
                "provider": "hash",
                "hash_dim": 256,
                "normalize": True,
                "batch_size": 4,
                "query_prefix": "query: ",
                "document_prefix": "passage: ",
            },
            "vector_store": {
                "backend": "sqlite",
                "root": "artifacts/vector_db",
                "collection_A": "kb_A",
                "collection_B": "kb_B",
                "metric": "cosine",
                "store_similarity": True,
                "max_top_k": 20,
            },
            "retrieval": {"top_k": 3, "score_threshold": None},
            "index": {
                "cache_dir": "artifacts/cache",
                "log_dir": "artifacts/logs",
            },
        }
        self.cfg = Config.from_dict(self.config_data, self.root)

        records = {
            "A": [
                {
                    "chunk_id": "A-001",
                    "doc_id": "HK-DOC-01",
                    "strategy_id": "A",
                    "text": "The Peak Tram lower terminus is on Garden Road in Central, Hong Kong.",
                    "source": "https://example.invalid/hong-kong/central",
                    "location": "section: Get around",
                    "title": "Central",
                    "section": "Get around",
                },
                {
                    "chunk_id": "A-002",
                    "doc_id": "HK-DOC-02",
                    "strategy_id": "A",
                    "text": "The Star Ferry connects Central and Tsim Sha Tsui across Victoria Harbour.",
                    "source": "https://example.invalid/hong-kong/ferry",
                    "location": "section: Ferry",
                    "title": "Star Ferry",
                },
            ],
            "B": [
                {
                    "chunk_id": "B-001",
                    "doc_id": "HK-DOC-01",
                    "strategy_id": "B",
                    "text": "The Peak Tram lower terminus is on Garden Road in Central, Hong Kong.",
                    "source": "https://example.invalid/hong-kong/central",
                    "location": "combined section: Get around",
                    "title": "Central",
                    "section": "Get around",
                },
                {
                    "chunk_id": "B-002",
                    "doc_id": "HK-DOC-02",
                    "strategy_id": "B",
                    "text": "The Star Ferry connects Central and Tsim Sha Tsui across Victoria Harbour.",
                    "source": "https://example.invalid/hong-kong/ferry",
                    "location": "combined section: Ferry",
                    "title": "Star Ferry",
                },
            ],
        }
        for strategy, rows in records.items():
            path = self.chunks_dir / f"{strategy}.jsonl"
            path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                encoding="utf-8",
            )

        build(self.cfg, chunks_dir=self.chunks_dir, strict=True)

        # Match the production CLI path: M3 parses config.yaml into a mapping,
        # then dynamically loads src.m2_adapter:create_backend. Use absolute
        # temporary paths because M2 resolves mapping paths from the project root.
        adapter_config = copy.deepcopy(self.cfg.as_dict())
        adapter_config["corpus"]["chunks_dir"] = str(self.chunks_dir)
        adapter_config["vector_store"]["root"] = str(self.root / "artifacts" / "vector_db")
        adapter_config["index"]["cache_dir"] = str(self.root / "artifacts" / "cache")
        adapter_config["index"]["log_dir"] = str(self.root / "artifacts" / "logs")
        self.adapter_config = adapter_config
        self.backend = load_backend("src.m2_adapter:create_backend", adapter_config)
        self.addCleanup(self.backend.close)

    def test_m3_retrieves_through_real_m2_adapter_for_both_streams(self):
        query = "Where does the Peak Tram start?"
        for stream in ("A", "B"):
            with self.subTest(stream=stream):
                results = retrieve(
                    query, stream, backend=self.backend, config=self.cfg.as_dict()
                )
                self.assertTrue(results)
                self.assertEqual(results[0]["chunk_id"], f"{stream}-001")
                self.assertEqual(results[0]["strategy_id"], stream)
                self.assertEqual(results[0]["score_type"], "similarity")
                self.assertEqual(results[0]["metric"], "cosine")
                self.assertEqual(results[0]["rank"], 1)

    def test_query_prefix_is_applied_exactly_once(self):
        observed = []
        original_encode_raw = self.backend.embedder.encode_raw

        def capture(texts, batch_size=None):
            observed.extend(texts)
            return original_encode_raw(texts, batch_size=batch_size)

        self.backend.embedder.encode_raw = capture
        retrieve(
            "Where does the Peak Tram start?",
            "A",
            backend=self.backend,
            config=self.cfg.as_dict(),
        )
        self.assertEqual(observed, ["query: Where does the Peak Tram start?"])

    def test_m2_provenance_metadata_survives_m3_normalization(self):
        results = retrieve(
            "Where does the Peak Tram start?",
            "A",
            backend=self.backend,
            config=self.cfg.as_dict(),
        )
        self.assertEqual(results[0]["metadata"]["title"], "Central")
        self.assertEqual(results[0]["metadata"]["section"], "Get around")
        self.assertEqual(results[0]["source"], "https://example.invalid/hong-kong/central")
        self.assertEqual(results[0]["location"], "section: Get around")

    def test_m4_projection_keeps_only_required_fields(self):
        results = retrieve(
            "Where does the Peak Tram start?",
            "A",
            backend=self.backend,
            config=self.cfg.as_dict(),
        )
        chunks = to_generation_chunks(results)
        self.assertEqual(set(chunks[0]), {"doc_id", "chunk_id", "text"})
        self.assertEqual(chunks[0]["chunk_id"], "A-001")

    def test_cli_loads_m2_factory_and_emits_reproducible_metrics(self):
        config_path = self.root / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(self.adapter_config, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        output = io.StringIO()
        with redirect_stdout(output):
            exit_code = main([
                "--config", str(config_path),
                "--backend", "src.m2_adapter:create_backend",
                "--stream", "A",
                "--query", "Where does the Peak Tram start?",
            ])
        self.assertEqual(exit_code, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["data_status"], "hash_backend_not_semantic")
        self.assertGreaterEqual(payload["latency_ms"], 0)
        self.assertEqual(payload["embedding"]["provider"], "hash")
        self.assertTrue(payload["index_manifest"]["config_fingerprint"])
        self.assertEqual(payload["index_manifest"]["strategies"]["A"]["n_chunks"], 2)
        self.assertEqual(payload["results"][0]["chunk_id"], "A-001")
        self.assertEqual(payload["generation_chunks"][0]["chunk_id"], "A-001")


if __name__ == "__main__":
    unittest.main()
