"""Offline tests for M3. Fake embeddings/results are synthetic, not quality evidence."""
import unittest
from unittest.mock import patch

from src.retrieval import (
    BackendConfigurationError,
    BackendError,
    InvalidBackendResultError,
    InvalidQuestionError,
    RetrievalConfig,
    load_backend,
    retrieve,
    to_generation_chunks,
)


class FakeBackend:
    def __init__(self, hits=None, embed_error=None, search_error=None):
        self.hits = [] if hits is None else hits
        self.embed_error = embed_error
        self.search_error = search_error
        self.embedded_text = None
        self.search_args = None

    def embed_query(self, text):
        self.embedded_text = text
        if self.embed_error:
            raise self.embed_error
        return [0.1, 0.2, 0.3]

    def search(self, vector, *, top_k, stream):
        self.search_args = (vector, top_k, stream)
        if self.search_error:
            raise self.search_error
        return self.hits


def hit(chunk_id, score, text=None, **extra):
    return {
        "doc_id": "doc01",
        "chunk_id": chunk_id,
        "text": text or f"Text for {chunk_id}",
        "score": score,
        **extra,
    }


class RetrievalTests(unittest.TestCase):
    def test_top_k_stream_and_query_prefix_are_forwarded(self):
        backend = FakeBackend([hit("A_1", 0.8)])
        config = {
            "embedding": {"query_prefix": "query: "},
            "retrieval": {"top_k": 4},
            "vector_store": {"store_similarity": True},
        }
        result = retrieve("  What is this?  ", "a", backend=backend, config=config)
        self.assertEqual(backend.embedded_text, "query: What is this?")
        self.assertEqual(backend.search_args[1:], (4, "A"))
        self.assertEqual(result[0]["chunk_id"], "A_1")

    def test_explicit_top_k_overrides_config(self):
        backend = FakeBackend([])
        retrieve("Question", "B", 2, backend=backend, config=RetrievalConfig(top_k=5))
        self.assertEqual(backend.search_args[1:], (2, "B"))

    def test_similarity_scores_sorted_descending(self):
        backend = FakeBackend([hit("A_1", 0.3), hit("A_2", 0.9), hit("A_3", 0.6)])
        result = retrieve("Question", backend=backend)
        self.assertEqual([x["chunk_id"] for x in result], ["A_2", "A_3", "A_1"])

    def test_distance_scores_sorted_ascending(self):
        backend = FakeBackend([hit("A_1", 0.3), hit("A_2", 0.9), hit("A_3", 0.1)])
        result = retrieve(
            "Question", backend=backend,
            config=RetrievalConfig(store_similarity=False),
        )
        self.assertEqual([x["chunk_id"] for x in result], ["A_3", "A_1", "A_2"])

    def test_similarity_threshold(self):
        backend = FakeBackend([hit("A_1", 0.3), hit("A_2", 0.9)])
        result = retrieve(
            "Question", backend=backend,
            config=RetrievalConfig(score_threshold=0.5),
        )
        self.assertEqual([x["chunk_id"] for x in result], ["A_2"])

    def test_top_k_is_an_upper_bound_after_threshold_filtering(self):
        backend = FakeBackend([hit("A_1", 0.9), hit("A_2", 0.4), hit("A_3", 0.8)])
        result = retrieve(
            "Question", top_k=3, backend=backend,
            config=RetrievalConfig(score_threshold=0.85),
        )
        self.assertEqual([x["chunk_id"] for x in result], ["A_1"])
        self.assertLessEqual(len(result), 3)

    def test_below_threshold_duplicate_does_not_hide_qualifying_hit(self):
        backend = FakeBackend([hit("A_1", 0.2), hit("A_1", 0.9)])
        result = retrieve(
            "Question", backend=backend,
            config=RetrievalConfig(score_threshold=0.5),
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["score"], 0.9)

    def test_best_scoring_duplicate_is_kept(self):
        backend = FakeBackend([hit("A_1", 0.7), hit("A_1", 0.95)])
        result = retrieve("Question", backend=backend)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["score"], 0.95)

    def test_m2_meta_and_score_fields_are_preserved(self):
        backend = FakeBackend([hit(
            "A_1", 0.91, strategy_id="A", score_type="similarity",
            metric="cosine", n_chars=42, n_tokens=None,
            meta={"title": "Central", "section": "Get around"},
        )])
        result = retrieve("Question", backend=backend)
        self.assertEqual(result[0]["metadata"], {
            "title": "Central", "section": "Get around"
        })
        self.assertEqual(result[0]["score_type"], "similarity")
        self.assertEqual(result[0]["metric"], "cosine")
        self.assertEqual(result[0]["n_chars"], 42)
        self.assertEqual(result[0]["rank"], 1)

    def test_wrong_stream_from_backend_fails_closed(self):
        backend = FakeBackend([hit("A_1", 0.91, strategy_id="B")])
        with self.assertRaises(InvalidBackendResultError):
            retrieve("Question", "A", backend=backend)

    def test_score_type_conflict_fails_closed(self):
        backend = FakeBackend([hit("A_1", 0.91, score_type="distance")])
        with self.assertRaises(InvalidBackendResultError):
            retrieve("Question", "A", backend=backend)

    def test_configured_max_top_k_is_enforced(self):
        config = {
            "retrieval": {"top_k": 5},
            "vector_store": {"store_similarity": True, "max_top_k": 10},
        }
        backend = FakeBackend([])
        with self.assertRaises(InvalidQuestionError):
            retrieve("Question", top_k=11, backend=backend, config=config)
        self.assertIsNone(backend.embedded_text)

    def test_default_top_k_cannot_exceed_maximum(self):
        with self.assertRaises(BackendConfigurationError):
            RetrievalConfig.from_mapping({
                "retrieval": {"top_k": 11},
                "vector_store": {"max_top_k": 10},
            })

    def test_hybrid_bm25_uses_wide_candidate_pool_and_promotes_exact_evidence(self):
        backend = FakeBackend([
            hit("A_semantic", 0.95, text="Hong Kong International Airport is near the city centre."),
            hit(
                "A_gold", 0.70,
                text="Lantau Island has the airport, Hong Kong Disneyland and the Ngong Ping cable car.",
            ),
            hit("A_noise", 0.80, text="Restaurants and shopping streets are popular with visitors."),
        ])
        config = {
            "retrieval": {
                "top_k": 1, "candidate_k": 3,
                "rerank_method": "hybrid_bm25", "semantic_weight": 0.2,
            },
            "vector_store": {"store_similarity": True, "max_top_k": 3},
        }
        result = retrieve(
            "Which district has the airport, Hong Kong Disneyland and Ngong Ping cable car?",
            backend=backend,
            config=config,
        )
        self.assertEqual(backend.search_args[1], 3)
        self.assertEqual(result[0]["chunk_id"], "A_gold")
        self.assertEqual(result[0]["rerank_method"], "hybrid_bm25")
        self.assertGreater(result[0]["lexical_score"], 0.9)
        self.assertEqual(result[0]["rank"], 1)

    def test_hybrid_bm25_uses_m1_section_location_metadata(self):
        backend = FakeBackend([
            hit(
                "A_noise", 0.99,
                text="A general passage about sightseeing in the city.",
                location="See > Shopping",
            ),
            hit(
                "A_waterfront", 0.20,
                text="The Clock Tower, Avenue of Stars and Symphony of Lights are described here.",
                location="See > Tsim Sha Tsui Waterfront",
            ),
        ])
        config = {
            "retrieval": {
                "top_k": 1, "candidate_k": 2,
                "rerank_method": "hybrid_bm25", "semantic_weight": 0.0,
            },
            "vector_store": {"store_similarity": True, "max_top_k": 2},
        }
        result = retrieve(
            "Which sights are highlighted along the Tsim Sha Tsui waterfront?",
            backend=backend,
            config=config,
        )
        self.assertEqual(result[0]["chunk_id"], "A_waterfront")
        self.assertGreater(result[0]["location_bm25_score"], 0.0)
        self.assertGreater(result[0]["lexical_score"], 0.9)

    def test_hybrid_candidate_pool_cannot_exceed_m2_limit(self):
        with self.assertRaises(BackendConfigurationError):
            RetrievalConfig.from_mapping({
                "retrieval": {
                    "top_k": 5, "candidate_k": 11,
                    "rerank_method": "hybrid_bm25",
                },
                "vector_store": {"max_top_k": 10},
            })

    def test_negative_location_weight_is_rejected(self):
        with self.assertRaises(BackendConfigurationError):
            RetrievalConfig.from_mapping({
                "retrieval": {"top_k": 5, "location_weight": -1},
                "vector_store": {"max_top_k": 10},
            })

    def test_unknown_rerank_method_is_rejected(self):
        with self.assertRaises(BackendConfigurationError):
            RetrievalConfig.from_mapping({
                "retrieval": {"top_k": 5, "rerank_method": "magic"},
                "vector_store": {"max_top_k": 10},
            })

    def test_distance_threshold(self):
        backend = FakeBackend([hit("A_1", 0.3), hit("A_2", 0.9)])
        result = retrieve(
            "Question", backend=backend,
            config=RetrievalConfig(score_threshold=0.5, store_similarity=False),
        )
        self.assertEqual([x["chunk_id"] for x in result], ["A_1"])

    def test_empty_search_is_valid_empty_evidence(self):
        backend = FakeBackend([])
        self.assertEqual(retrieve("Question", backend=backend), [])

    def test_embedding_error_is_not_empty_result(self):
        backend = FakeBackend(embed_error=OSError("offline"))
        with self.assertRaises(BackendError):
            retrieve("Question", backend=backend)

    def test_vector_store_error_is_not_empty_result(self):
        backend = FakeBackend(search_error=OSError("offline"))
        with self.assertRaises(BackendError):
            retrieve("Question", backend=backend)

    def test_duplicate_doc_chunk_pairs_are_deduplicated(self):
        backend = FakeBackend([hit("A_1", 0.9), hit("A_1", 0.8), hit("A_2", 0.7)])
        result = retrieve("Question", backend=backend)
        self.assertEqual([x["chunk_id"] for x in result], ["A_1", "A_2"])

    def test_optional_metadata_is_preserved(self):
        backend = FakeBackend([
            hit("A_1", 0.9, source="lecture1.pdf", location="p.3",
                strategy_id="A", metadata={"section": "Intro"})
        ])
        result = retrieve("Question", backend=backend)
        self.assertEqual(result[0]["source"], "lecture1.pdf")
        self.assertEqual(result[0]["location"], "p.3")
        self.assertEqual(result[0]["strategy_id"], "A")
        self.assertEqual(result[0]["metadata"], {"section": "Intro"})

    def test_m4_adapter_returns_exact_required_fields(self):
        results = [{
            "doc_id": "doc01", "chunk_id": "A_1", "text": "Evidence",
            "score": 0.9, "source": "lecture1.pdf"
        }]
        self.assertEqual(to_generation_chunks(results), [{
            "doc_id": "doc01", "chunk_id": "A_1", "text": "Evidence"
        }])

    def test_m4_adapter_strips_chunk_text(self):
        results = [{
            "doc_id": "doc01", "chunk_id": "A_1", "text": "  padded evidence  "
        }]
        self.assertEqual(to_generation_chunks(results), [{
            "doc_id": "doc01", "chunk_id": "A_1", "text": "padded evidence"
        }])

    def test_backend_import_failure_is_wrapped_as_configuration_error(self):
        with patch("src.retrieval.importlib.import_module", side_effect=RuntimeError("import failed")):
            with self.assertRaises(BackendConfigurationError):
                load_backend("src.m2_adapter:create_backend", {})

    def test_backend_factory_initialization_failure_is_wrapped(self):
        def fail_factory(config):
            raise RuntimeError("initialization failed")

        class FakeModule:
            create_backend = staticmethod(fail_factory)

        with patch("src.retrieval.importlib.import_module", return_value=FakeModule):
            with self.assertRaises(BackendConfigurationError):
                load_backend("src.m2_adapter:create_backend", {})

    def test_invalid_question_and_stream(self):
        backend = FakeBackend()
        with self.assertRaises(InvalidQuestionError):
            retrieve("  ", backend=backend)
        with self.assertRaises(InvalidQuestionError):
            retrieve("Question", "C", backend=backend)

    def test_missing_backend_contract(self):
        with self.assertRaises(BackendConfigurationError):
            retrieve("Question", backend=object())

    def test_malformed_search_hit_fails_closed(self):
        backend = FakeBackend([{"doc_id": "doc01", "chunk_id": "A_1", "text": "No score"}])
        with self.assertRaises(InvalidBackendResultError):
            retrieve("Question", backend=backend)

    def test_non_finite_score_fails_closed(self):
        backend = FakeBackend([hit("A_1", float("nan"))])
        with self.assertRaises(InvalidBackendResultError):
            retrieve("Question", backend=backend)

    def test_m4_incompatible_id_fails_closed(self):
        backend = FakeBackend([{
            "doc_id": "文档", "chunk_id": "A_1", "text": "Evidence", "score": 0.9
        }])
        with self.assertRaises(InvalidBackendResultError):
            retrieve("Question", backend=backend)

    def test_invalid_config_fails(self):
        with self.assertRaises(BackendConfigurationError):
            RetrievalConfig.from_mapping({"retrieval": {"top_k": 0}})


if __name__ == "__main__":
    unittest.main()
