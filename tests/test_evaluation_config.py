"""Offline regression tests for M5 config wiring and API-call safety."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src.evaluate import _load_real_runtime, run_real
from src.validate_eval_set import DatasetError


class EvaluationConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = self.root / "config.yaml"
        self.config.write_text(
            "retrieval:\n"
            "  top_k: 5\n"
            "generation:\n"
            "  provider: deepseek\n"
            "  retry_limit: 0\n"
            "  max_tokens: 777\n"
            "  temperature: 0.25\n",
            encoding="utf-8",
        )

    def test_real_runtime_forwards_all_shared_generation_settings(self):
        backend = Mock()
        answer = Mock(return_value={"status": "answered"})
        with patch("src.m2_adapter.create_backend", return_value=backend) as factory, \
             patch("src.generate.answer", answer), \
             patch("src.retrieval.retrieve", return_value=[]):
            config, actual_backend, retrieve_fn, answer_fn, retry = _load_real_runtime(self.config)
            result = answer_fn("Question?", [{"doc_id": "DOC01", "chunk_id": "c1", "text": "Evidence."}])
        self.assertIs(actual_backend, backend)
        self.assertEqual(retry, 0)
        self.assertEqual(result["status"], "answered")
        factory.assert_called_once()
        answer.assert_called_once_with(
            "Question?",
            [{"doc_id": "DOC01", "chunk_id": "c1", "text": "Evidence."}],
            retry_limit=0, provider="deepseek", max_tokens=777, temperature=0.25,
        )

    def test_invalid_config_fails_before_opening_vector_backend(self):
        self.config.write_text(
            "retrieval:\n  top_k: 5\ngeneration:\n  retry_limit: 0\n  max_tokens: 0\n",
            encoding="utf-8",
        )
        with patch("src.m2_adapter.create_backend") as factory:
            with self.assertRaisesRegex(DatasetError, "max_tokens"):
                _load_real_runtime(self.config)
        factory.assert_not_called()

    def test_bool_retry_limit_is_not_accepted_as_integer(self):
        self.config.write_text(
            "retrieval:\n  top_k: 5\ngeneration:\n  retry_limit: true\n",
            encoding="utf-8",
        )
        with patch("src.m2_adapter.create_backend") as factory:
            with self.assertRaisesRegex(DatasetError, "retry_limit"):
                _load_real_runtime(self.config)
        factory.assert_not_called()

    def test_real_evaluation_requires_five_unanswerable_questions_by_default(self):
        questions = [
            {
                "qid": "Q{:02d}".format(i),
                "question": "Question {}?".format(i),
                "answerable": True,
                "reference_answer": "A source-backed answer.",
                "gold_evidence": [{"doc_id": "DOC01", "text": "The source states evidence."}],
            }
            for i in range(20)
        ]
        index_a = {"DOC01_A_0001": {
            "doc_id": "DOC01", "chunk_id": "DOC01_A_0001",
            "text": "The source states evidence.", "strategy_id": "A",
        }}
        index_b = {"DOC01_B_0001": {
            "doc_id": "DOC01", "chunk_id": "DOC01_B_0001",
            "text": "The source states evidence.", "strategy_id": "B",
        }}
        with patch("src.evaluate.read_jsonl", return_value=questions), \
             patch("src.evaluate.load_chunk_index", side_effect=[index_a, index_b]), \
             patch("src.evaluate._load_real_runtime") as runtime:
            result = run_real(
                self.root / "qa.jsonl", self.root / "A.jsonl", self.root / "B.jsonl",
                self.config, estimate_only=True,
            )
        self.assertEqual(result, 2)
        runtime.assert_not_called()

    def test_estimate_only_does_not_call_m4(self):
        questions = []
        for i in range(20):
            questions.append({
                "qid": "A{:02d}".format(i), "question": "Answerable {}?".format(i),
                "answerable": True, "reference_answer": "Answer.",
                "gold_evidence": [{"doc_id": "DOC01", "text": "The source states evidence."}],
            })
        for i in range(5):
            questions.append({
                "qid": "U{:02d}".format(i), "question": "Unanswerable {}?".format(i),
                "answerable": False, "gold_evidence": [],
            })
        index_a = {"DOC01_A_0001": {
            "doc_id": "DOC01", "chunk_id": "DOC01_A_0001",
            "text": "The source states evidence.", "strategy_id": "A",
        }}
        index_b = {"DOC01_B_0001": {
            "doc_id": "DOC01", "chunk_id": "DOC01_B_0001",
            "text": "The source states evidence.", "strategy_id": "B",
        }}
        backend = Mock()
        answer = Mock()
        retrieval = Mock(return_value=[index_a["DOC01_A_0001"]])
        with patch("src.evaluate.read_jsonl", return_value=questions), \
             patch("src.evaluate.load_chunk_index", side_effect=[index_a, index_b]), \
             patch("src.evaluate._load_real_runtime", return_value=(
                 {"retrieval": {"top_k": 5}}, backend, retrieval, answer, 0,
             )):
            result = run_real(
                self.root / "qa.jsonl", self.root / "A.jsonl", self.root / "B.jsonl",
                self.config, estimate_only=True,
            )
        self.assertEqual(result, 0)
        answer.assert_not_called()
        backend.close.assert_called_once()

    def test_invalid_strategy_and_boolean_approval_are_rejected(self):
        with self.assertRaisesRegex(DatasetError, "strategies"):
            run_real(
                self.root / "qa.jsonl", self.root / "A.jsonl", self.root / "B.jsonl",
                self.config, strategies=("C",),
            )
        with self.assertRaisesRegex(DatasetError, "approved_max_llm_calls"):
            run_real(
                self.root / "qa.jsonl", self.root / "A.jsonl", self.root / "B.jsonl",
                self.config, approved_max_llm_calls=True,
            )


if __name__ == "__main__":
    unittest.main()
