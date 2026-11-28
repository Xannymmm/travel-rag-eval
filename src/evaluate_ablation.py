"""Retrieval-only A/B location-weight ablation; never calls an LLM."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.evaluate import _load_real_runtime
from src.validate_eval_set import load_chunk_index, read_jsonl, validate_questions


def run(questions_path: Path, config_path: Path, output: Path, top_k: int = 5):
    import yaml
    questions = read_jsonl(questions_path)
    indexes = {"A": load_chunk_index(Path("data/chunks/A.jsonl"), "A"),
               "B": load_chunk_index(Path("data/chunks/B.jsonl"), "B")}
    valid = validate_questions(questions, indexes["A"], indexes["B"], min_answerable=20)
    if not valid["ok"]: raise ValueError("invalid dataset: " + "; ".join(valid["errors"]))
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    default_weight = float(config["retrieval"]["location_weight"])
    output_rows = []
    for weight_name, weight in (("location_weight_0", 0.0), ("m3_default", default_weight)):
        experiment = json.loads(json.dumps(config))
        experiment["retrieval"]["location_weight"] = weight
        _, backend, retrieve_fn, _, _ = _load_real_runtime(config_path)
        # Build retrieval closure with the experimental weight, preserving all other frozen settings.
        from src.retrieval import retrieve
        def run_retrieve(q, stream, k):
            return retrieve(str(q["question"]), stream=stream, top_k=k, backend=backend, config=experiment)
        for strategy in ("A", "B"):
            hits_total = 0
            errors = 0
            for question in questions:
                if not question["answerable"]: continue
                gold = set(valid["mappings"][question["qid"]][strategy])
                try:
                    hits = run_retrieve(question, strategy, top_k)
                    hits_total += bool(gold & {str(h.get("chunk_id", "")) for h in hits[:top_k]})
                except Exception as exc:
                    errors += 1
                    output_rows.append({"experiment": weight_name, "location_weight": weight, "strategy": strategy,
                                        "qid": question["qid"], "hit_at_k": 0, "error": f"{type(exc).__name__}: {exc}"})
            denom = sum(bool(q["answerable"]) for q in questions)
            output_rows.append({"experiment": weight_name, "location_weight": weight, "strategy": strategy,
                                "qid": "SUMMARY", "hit_at_k": round(hits_total / denom, 4) if denom else "",
                                "error_count": errors, "denominator": denom})
        close = getattr(backend, "close", None)
        if callable(close): close()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in output_rows for key in row}))
        writer.writeheader(); writer.writerows(output_rows)
    print(f"Wrote {output}; retrieval only, no LLM calls.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--questions", default="data/eval/qa.jsonl")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--output", default="results/ablation_hit_at_k.csv")
    p.add_argument("--top-k", type=int, default=5)
    a = p.parse_args(); run(Path(a.questions), Path(a.config), Path(a.output), a.top_k)


if __name__ == "__main__": main()
