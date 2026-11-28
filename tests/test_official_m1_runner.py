"""Offline tests for the official M1 dataset contract used by the real M3 runner."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_m3_official_m1 import hit_metrics, validate_m1_dataset


class OfficialM1RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for folder in ("data/chunks", "data/clean", "data/raw", "data/eval"):
            (self.root / folder).mkdir(parents=True, exist_ok=True)

        self.manifest_rows = []
        self.records = {"A": [], "B": []}
        self.qa = []
        for index, doc_id in enumerate(("DOC01", "DOC02", "DOC03", "DOC04"), start=1):
            title = f"Document {index}"
            source_url = f"https://example.org/revision/{index}"
            clean_text = f"Evidence for {doc_id} with a useful factual statement."
            (self.root / "data/clean" / f"{doc_id}.txt").write_text(
                clean_text, encoding="utf-8"
            )
            raw_name = f"doc{index:02d}.html"
            raw_bytes = f"<html>source {doc_id}</html>".encode()
            (self.root / "data/raw" / raw_name).write_bytes(raw_bytes)
            import hashlib
            raw_hash = hashlib.sha256(raw_bytes).hexdigest()
            revision_id = 1000 + index
            (self.root / "data/clean" / f"{doc_id}_clean_stats.json").write_text(
                json.dumps({"cleaned_characters": len(clean_text)}), encoding="utf-8"
            )
            (self.root / "data/raw" / f"doc{index:02d}_metadata.json").write_text(
                json.dumps({"raw_sha256": raw_hash, "revision_id": revision_id}),
                encoding="utf-8",
            )
            self.manifest_rows.append({
                "doc_id": doc_id,
                "title": title,
                "source_url": source_url,
                "revision_id": str(revision_id),
                "license": "CC BY-SA 4.0",
                "raw_file": raw_name,
                "raw_sha256": raw_hash,
                "cleaned_characters": str(len(clean_text)),
            })

            for strategy in ("A", "B"):
                record = {
                    "chunk_id": f"{doc_id}_{strategy}_0000",
                    "doc_id": doc_id,
                    "chunk_index": 0,
                    "text": clean_text,
                    "source": source_url,
                    "location": "Introduction",
                    "strategy_id": strategy,
                    "start_char": 0,
                    "end_char": len(clean_text),
                    "char_count": len(clean_text),
                }
                self.records[strategy].append(record)

            self.qa.append({
                "qid": f"M1_Q{index:02d}",
                "question": f"What is the fact for {doc_id}?",
                "reference_answer": f"Evidence for {doc_id}.",
                "doc_id": doc_id,
                "chunk_id_A": [f"{doc_id}_A_0000"],
                "chunk_id_B": [f"{doc_id}_B_0000"],
            })

        with (self.root / "data/manifest.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.manifest_rows[0]))
            writer.writeheader()
            writer.writerows(self.manifest_rows)

        for strategy, records in self.records.items():
            with (self.root / "data/chunks" / f"{strategy}.jsonl").open(
                "w", encoding="utf-8"
            ) as handle:
                for record in records:
                    handle.write(json.dumps(record) + "\n")

        with (self.root / "data/eval/m1_candidate_qa_mapped.jsonl").open(
            "w", encoding="utf-8"
        ) as handle:
            for case in self.qa:
                handle.write(json.dumps(case) + "\n")

    def tearDown(self):
        self.temp.cleanup()

    def test_validates_all_m1_sources_offsets_chunks_and_qa_mappings(self):
        result = validate_m1_dataset(self.root, expected_counts=None)
        self.assertEqual(result["m1_dataset_status"], "official_committed_m1_data")
        self.assertEqual(result["strategies"]["A"]["chunk_count"], 4)
        self.assertEqual(result["strategies"]["B"]["chunk_count"], 4)
        self.assertEqual(result["strategies"]["A"]["offset_correspondence_errors"], 0)
        self.assertTrue(result["a_b_chunk_ids_disjoint"])
        self.assertEqual(result["qa"]["count"], 4)

    def test_rejects_source_offset_mismatch(self):
        path = self.root / "data/chunks/A.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        records[0]["text"] = "Changed evidence that does not match the source."
        records[0]["char_count"] = len(records[0]["text"])
        path.write_text("".join(json.dumps(item) + "\n" for item in records))
        with self.assertRaisesRegex(RuntimeError, "source-offset mismatches"):
            validate_m1_dataset(self.root, expected_counts=None)

    def test_rejects_qa_mapping_to_wrong_document(self):
        path = self.root / "data/eval/m1_candidate_qa_mapped.jsonl"
        cases = [json.loads(line) for line in path.read_text().splitlines()]
        cases[0]["chunk_id_A"] = ["DOC02_A_0000"]
        path.write_text("".join(json.dumps(item) + "\n" for item in cases))
        with self.assertRaisesRegex(RuntimeError, "belongs to another document"):
            validate_m1_dataset(self.root, expected_counts=None)

    def test_hit_metrics_uses_explicit_gold_ids(self):
        hits = [
            {"chunk_id": "not-gold"},
            {"chunk_id": "gold-2"},
            {"chunk_id": "gold-1"},
        ]
        result = hit_metrics(hits, ["gold-1", "gold-2"])
        self.assertEqual(result["hit_at_k"], {"1": 0, "3": 1, "5": 1})
        self.assertEqual(result["first_gold_rank"], 2)
        self.assertEqual(result["reciprocal_rank_at_5"], 0.5)
        self.assertEqual(result["gold_recall_at_k"], {"1": 0.0, "3": 1.0, "5": 1.0})
        self.assertEqual(result["all_gold_at_k"], {"1": 0, "3": 1, "5": 1})


if __name__ == "__main__":
    unittest.main()
