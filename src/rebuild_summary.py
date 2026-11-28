"""Rebuild summary.csv from per_question.csv, respecting append-only reruns."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from src.evaluate import _write_outputs


def _truth(value: str) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes")


def _number(value: str) -> Any:
    if value is None or str(value).strip() == "":
        return ""
    try:
        return int(value)
    except ValueError:
        return value


def rebuild(per_question: Path, summary: Path) -> None:
    with per_question.open("r", encoding="utf-8-sig", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))
    latest = {}
    latest_indices = {}
    for index, row in enumerate(raw_rows):
        key = (row.get("qid"), row.get("strategy") or row.get("stream"))
        prior = latest.get(key)
        if prior is None or row.get("result_use") == "补跑" or prior.get("result_use") != "补跑":
            latest[key] = row
            latest_indices[key] = index
    effective = []
    for row in latest.values():
        item = dict(row)
        item["answerable"] = _truth(item.get("answerable", ""))
        for key in ("hit_at_k", "human_correct", "refusal_correct", "attempts"):
            item[key] = _number(item.get(key, ""))
        cv = item.get("citations_valid_for_retrieval", "").strip().lower()
        item["citations_valid_for_retrieval"] = True if cv in ("true", "1") else False if cv in ("false", "0") else ""
        effective.append(item)
    historical_errors = [row for index, row in enumerate(raw_rows)
                         if latest_indices.get((row.get("qid"), row.get("strategy") or row.get("stream"))) != index
                         and (row.get("status") == "error" or row.get("run_error", "").strip())]
    canonical_row = next((row for row in raw_rows if row.get("result_use") != "\u8865\u8dd1"),
                         raw_rows[0] if raw_rows else {})
    canonical_config = canonical_row.get("run_config", "{}")

    tmp_root = Path("tmp")
    tmp_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="m5-summary-", dir=str(tmp_root)) as tmp_dir:
        _, generated_summary = _write_outputs(effective, Path(tmp_dir), "real")
        with generated_summary.open("r", encoding="utf-8-sig", newline="") as handle:
            summaries = list(csv.DictReader(handle))
            fields = list(summaries[0].keys()) if summaries else []
        for field in ("historical_error_count", "historical_error_qids"):
            if field not in fields:
                fields.append(field)
        for item in summaries:
            # The shared run settings come from the original full-run row;
            # a one-off retry row has a narrower strategy/run label.
            item["run_config"] = canonical_config
            stream = item.get("stream", "")
            if stream == "M1_Q01-Q04 excluded (20 answerable)":
                relevant = [r for r in historical_errors if r.get("qid") not in {"M1_Q01", "M1_Q02", "M1_Q03", "M1_Q04"}]
            else:
                relevant = [r for r in historical_errors if (r.get("strategy") or r.get("stream")) == stream]
            item["historical_error_count"] = len(relevant)
            item["historical_error_qids"] = json.dumps([
                {"qid": r.get("qid"), "strategy": r.get("strategy") or r.get("stream"),
                 "error_code": r.get("error_code", ""), "run_error": r.get("run_error", "")}
                for r in relevant], ensure_ascii=False)
        summary.parent.mkdir(parents=True, exist_ok=True)
        with summary.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(summaries)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-question", default="results/per_question.csv")
    parser.add_argument("--summary", default="results/summary.csv")
    args = parser.parse_args()
    rebuild(Path(args.per_question), Path(args.summary))
    print("Rebuilt {} from {} (latest tagged retries used for current metrics).".format(args.summary, args.per_question))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
