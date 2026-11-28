#!/usr/bin/env python3
"""Validate real M3 retrieval payloads with M4's production answer() input gate.

No LLM key is loaded and no paid API request is made. A non-empty payload must
reach M4's configuration_error (after input validation), not invalid_input.
An empty payload must reach M4's normal insufficient_evidence response.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path


def load_m4_generate(m4_source: Path):
    source_file = m4_source.resolve() / "src" / "generate.py"
    if not source_file.is_file():
        raise FileNotFoundError(f"M4 production module not found: {source_file}")
    spec = importlib.util.spec_from_file_location("m4_production_generate", source_file)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load M4 production generation module.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(m4_source: Path, handoff_path: Path, output_path: Path) -> dict:
    # Explicitly prevent accidental paid calls even if the runner environment
    # happens to contain a developer's local LLM configuration.
    for name in ("LLM_API_URL", "LLM_MODEL", "LLM_API_KEY"):
        os.environ.pop(name, None)

    m4 = load_m4_generate(m4_source)
    rows = [
        json.loads(line)
        for line in handoff_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise RuntimeError("M3 produced an empty handoff file.")

    checked = []
    for row in rows:
        chunks = row.get("retrieved_chunks")
        result = m4.answer(row.get("question"), chunks, retry_limit=0)
        if not isinstance(chunks, list):
            raise RuntimeError(f"{row.get('qid')}/{row.get('stream')}: chunks is not a list.")
        if chunks:
            if result.get("error_code") == "invalid_input":
                raise RuntimeError(
                    f"M4 rejected M3's real retrieval payload: {row.get('qid')}/{row.get('stream')}."
                )
            if result.get("error_code") != "configuration_error":
                raise RuntimeError(
                    "Expected M4 to validate the input then stop for missing API configuration; "
                    f"got {result!r} for {row.get('qid')}/{row.get('stream')}."
                )
            contract_status = "accepted_by_m4_input_validator"
        else:
            if result.get("status") != "insufficient_evidence":
                raise RuntimeError(
                    f"M4 did not preserve empty-evidence behavior for {row.get('qid')}/{row.get('stream')}."
                )
            contract_status = "accepted_as_insufficient_evidence"

        checked.append({
            "qid": row["qid"],
            "stream": row["stream"],
            "retrieved_chunk_count": len(chunks),
            "m4_status_without_api_credentials": result.get("status"),
            "m4_error_code_without_api_credentials": result.get("error_code"),
            "contract_status": contract_status,
        })

    output = {
        "m4_module": str((m4_source / "src" / "generate.py").resolve()),
        "api_called": False,
        "credentials_loaded": False,
        "records_checked": len(checked),
        "accepted_records": len(checked),
        "records": checked,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate M3's real handoff with M4's actual input validator.")
    parser.add_argument("--m4-source", type=Path, required=True)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        run(args.m4_source, args.handoff, args.output)
        return 0
    except Exception as exc:
        print(f"M3-M4 HANDOFF VALIDATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
