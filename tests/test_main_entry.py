"""M3 main.py regression tests: real retrieval path and strict LLM call isolation."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import main


class MainEntryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.config_path = Path(self.temp.name) / "config.yaml"
        self.config_path.write_text(
            "retrieval:\n  top_k: 5\ngeneration:\n  retry_limit: 0\n  provider: deepseek\n",
            encoding="utf-8",
        )
        self.hit = {
            "doc_id": "DOC01", "chunk_id": "DOC01_A_0001",
            "text": "The five districts are listed in this travel guide.",
            "score": 0.8, "strategy_id": "A",
        }
        self.backend = Mock()
        self.backend.close = Mock()
        self.patch_backend = patch("src.retrieval.load_backend", return_value=self.backend)
        self.patch_retrieve = patch("src.retrieval.retrieve", return_value=[dict(self.hit)])
        self.patch_project = patch("src.retrieval.to_generation_chunks", return_value=[
            {key: self.hit[key] for key in ("doc_id", "chunk_id", "text")}
        ])
        self.factory = self.patch_backend.start()
        self.retrieve_fn = self.patch_retrieve.start()
        self.project_fn = self.patch_project.start()
        self.addCleanup(self.patch_backend.stop)
        self.addCleanup(self.patch_retrieve.stop)
        self.addCleanup(self.patch_project.stop)

    def test_default_real_retrieval_runs_without_m4_import_or_llm_call(self):
        with patch.dict(sys.modules, {"src.generate": None}):
            result = main.run_query("Where are Hong Kong's districts?", "A", self.config_path)
        self.assertEqual(result["status"], "approval_required")
        self.assertEqual(result["retrieval_status"], "ok")
        self.assertEqual(result["result_use"], "REAL_RETRIEVAL_ONLY_NO_LLM_CALL")
        self.assertEqual(result["live_api_calls_max"], 1)
        self.assertEqual(result["retrieved"][0]["chunk_id"], "DOC01_A_0001")
        self.assertIsNone(result["generation"])
        self.backend.close.assert_called_once()

    def test_empty_retrieval_is_successful_no_evidence_not_backend_failure(self):
        self.retrieve_fn.return_value = []
        self.project_fn.return_value = []
        with patch.dict(sys.modules, {"src.generate": None}):
            result = main.run_query("Unanswerable question", "B", self.config_path)
        self.assertEqual(result["retrieval_status"], "ok")
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["retrieved"], [])
        self.assertEqual(result["generation"]["status"], "insufficient_evidence")
        self.assertEqual(result["live_api_calls_max"], 0)

    def test_retrieval_backend_failure_is_not_mislabeled_empty_evidence(self):
        from src.retrieval import BackendError
        self.retrieve_fn.side_effect = BackendError("Vector-store search failed.")
        result = main.run_query("Question", "A", self.config_path)
        self.assertEqual(result["status"], "retrieval_error")
        self.assertEqual(result["retrieval_status"], "error")
        self.assertIsNone(result["retrieved"])
        self.assertIsNone(result["generation"])
        self.backend.close.assert_called_once()

    def test_backend_factory_failure_is_returned_as_retrieval_error(self):
        self.factory.side_effect = RuntimeError("M2 index missing")
        result = main.run_query("Question", "A", self.config_path)
        self.assertEqual(result["status"], "retrieval_error")
        self.assertIsNone(result["retrieved"])

    def test_wrong_approval_bound_never_calls_m4(self):
        with patch.dict(sys.modules, {"src.generate": None}):
            result = main.run_query(
                "Where is the source?", "A", self.config_path, approved_max_llm_calls=2
            )
        self.assertEqual(result["status"], "approval_required")
        self.assertEqual(result["result_use"], "REAL_RETRIEVAL_ONLY_NO_LLM_CALL")

    def test_explicit_approval_calls_real_m4_function_with_exact_chunks(self):
        generated = {
            "answer": "The source describes Hong Kong. [DOC01:DOC01_A_0001]",
            "status": "answered",
            "citations": [{"doc_id": "DOC01", "chunk_id": "DOC01_A_0001"}],
            "claims": [],
        }
        module = types.ModuleType("src.generate")
        module.answer = Mock(return_value=generated)
        with patch.dict(sys.modules, {"src.generate": module}):
            result = main.run_query(
                "Where is the source?", "A", self.config_path, approved_max_llm_calls=1
            )
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["result_use"], "REAL_GENERATION_REQUIRES_HUMAN_REVIEW")
        module.answer.assert_called_once_with(
            "Where is the source?",
            [{"doc_id": "DOC01", "chunk_id": "DOC01_A_0001",
              "text": "The five districts are listed in this travel guide."}],
            retry_limit=0, provider="deepseek", max_tokens=512, temperature=0,
        )


    def test_m4_categorical_api_error_is_preserved_without_raw_exception(self):
        module = types.ModuleType("src.generate")
        module.answer = Mock(return_value={
            "status": "error", "error_code": "http_429",
            "answer": "Generation failed.", "claims": [], "citations": [], "attempts": 1,
        })
        with patch.dict(sys.modules, {"src.generate": module}):
            result = main.run_query(
                "Where is the source?", "A", self.config_path, approved_max_llm_calls=1
            )
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["generation_error_code"], "http_429")
        self.assertEqual(result["generation_attempts"], 1)
        self.assertEqual(result["result_use"], "REAL_GENERATION_ERROR")
        self.assertNotIn("SECRET", json.dumps(result))

    def test_generation_config_limits_are_validated_before_m2_load(self):
        self.config_path.write_text(
            "retrieval:\n  top_k: 5\ngeneration:\n  retry_limit: 0\n  max_tokens: 0\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "max_tokens"):
            main.run_query("Question", "A", self.config_path)
        self.factory.assert_not_called()

    def test_mock_requires_explicit_flag_and_is_marked_synthetic(self):
        module = types.ModuleType("src.generate")
        module.answer = Mock(return_value={"status": "answered", "answer": "SYNTHETIC"})
        with patch.dict(sys.modules, {"src.generate": module}):
            result = main.run_query("Question", "A", self.config_path, mock_generation=True)
        self.assertEqual(result["result_use"], "SYNTHETIC_NOT_FOR_REPORT")
        called = module.answer.call_args
        self.assertTrue(callable(called.kwargs["completion"]))
        self.assertEqual(called.kwargs["retry_limit"], 0)

    def test_rejects_mock_and_live_approval_combination(self):
        with self.assertRaisesRegex(ValueError, "combine"):
            main.run_query(
                "Question", "A", self.config_path,
                mock_generation=True, approved_max_llm_calls=1,
            )

    def test_invalid_question_is_rejected_before_loading_m2(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            main.run_query("  ", "A", self.config_path)
        self.factory.assert_not_called()

    def test_m4_not_merged_returns_generation_error_without_fabricating_answer(self):
        with patch.dict(sys.modules, {"src.generate": None}):
            result = main.run_query(
                "Question", "A", self.config_path, approved_max_llm_calls=1
            )
        self.assertEqual(result["status"], "generation_error")
        self.assertIsNone(result["generation"])
        self.assertEqual(result["result_use"], "M4_NOT_YET_MERGED")

    def test_main_renders_retrieval_only_as_json(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = main.main([
                "--stream", "A", "--query", "Where is the source?",
                "--config", str(self.config_path),
            ])
        self.assertEqual(code, 0)
        parsed = json.loads(output.getvalue())
        self.assertEqual(parsed["status"], "approval_required")
        self.assertEqual(parsed["retrieved"][0]["doc_id"], "DOC01")


if __name__ == "__main__":
    unittest.main()
