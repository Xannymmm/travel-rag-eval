"""Test source-backed M3 supplemental labels without embedding/network calls."""
import unittest

from scripts.evaluate_m3_supplemental import map_source_anchored_labels


class SourceAnchoredSupplementalTests(unittest.TestCase):
    def setUp(self):
        self.case = {
            "qid": "M3_DIAG_01",
            "doc_id": "DOC01",
            "question": "Which shore has the urban development?",
            "reference_answer": "The northern shore.",
            "evidence_quote": "Urban development is concentrated along the northern shore.",
            "label_status": "developer_source_anchored_not_M5_reviewed",
        }
        self.text = "Urban development is concentrated along the northern shore."
        self.records = {
            "A": {"DOC01_A_0001": {"doc_id": "DOC01", "text": self.text}},
            "B": {"DOC01_B_0000": {"doc_id": "DOC01", "text": self.text}},
        }
        self.sources = {"DOC01": "Heading\n" + self.text}

    def test_maps_same_source_quote_to_original_m1_ids_before_search(self):
        result = map_source_anchored_labels([self.case], self.records, self.sources, {"M1_Q01"})
        self.assertEqual(result[0]["mapped_gold_ids"], {
            "A": ["DOC01_A_0001"], "B": ["DOC01_B_0000"],
        })

    def test_refuses_evidence_quote_absent_from_original_clean_text(self):
        edited = {**self.case, "evidence_quote": "There are no such words in the article"}
        with self.assertRaisesRegex(ValueError, "absent from the original"):
            map_source_anchored_labels([edited], self.records, self.sources, set())

    def test_refuses_quote_without_evidence_in_one_strategy(self):
        self.records["B"] = {"DOC01_B_0000": {"doc_id": "DOC01", "text": "Unrelated section content"}}
        with self.assertRaisesRegex(ValueError, "no M1 B chunk"):
            map_source_anchored_labels([self.case], self.records, self.sources, set())

    def test_refuses_tuning_question_or_misleading_gold_status(self):
        with self.assertRaisesRegex(ValueError, "Repeated or M1-tuning"):
            map_source_anchored_labels([self.case], self.records, self.sources, {"M3_DIAG_01"})
        edited = {**self.case, "label_status": "official_M5_reviewed"}
        with self.assertRaisesRegex(ValueError, "lack of M5 review"):
            map_source_anchored_labels([edited], self.records, self.sources, set())


if __name__ == "__main__":
    unittest.main()
