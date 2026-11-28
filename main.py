"""M3-owned command-line entry point for real retrieval and optional M4 generation.

Retrieval uses the real M2 adapter and does not depend on M4 being installed.
The default NEVER makes a paid LLM request. M4 is loaded only when an
explicit --approved-max-llm-calls matches the configured maximum, or when
--mock-generation is explicitly requested for a synthetic contract smoke test.

A successful zero-hit search is insufficient_evidence; backend failures are
retrieval_error. A generated claim is not assumed correct merely because M4
validated its citation IDs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from numbers import Real
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


def _load_config(path: Path) -> Mapping[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required: install project requirements") from exc
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeError(f"Cannot load project config {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise RuntimeError(f"{path} must contain a YAML mapping")
    return value


def _mock_completion(messages: Sequence[Mapping[str, str]]) -> str:
    """Explicitly synthetic M4 contract test output; not a factual answer."""
    try:
        payload = json.loads(messages[-1]["content"])
        chunks = payload["retrieved_chunks"]
        refs = [{"doc_id": chunk["doc_id"], "chunk_id": chunk["chunk_id"]}
                for chunk in chunks[:1]]
    except (IndexError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Mock completion received an invalid M4 payload") from exc
    if not refs:
        return json.dumps({"status": "insufficient_evidence", "claims": []})
    return json.dumps({
        "status": "answered",
        "claims": [{
            "text": "SYNTHETIC MOCK ONLY; not a factual answer.",
            "citations": refs,
        }],
    })


def _retrieval_failure(question: str, stream: str, exc: Exception) -> dict[str, Any]:
    # No empty evidence list masquerading as a successful no-hit search.
    return {
        "question": question,
        "stream": stream,
        "status": "retrieval_error",
        "retrieval_status": "error",
        "error_type": type(exc).__name__,
        "error": str(exc),
        "retrieved": None,
        "generation_chunks": None,
        "generation": None,
        "result_use": "NOT_A_RESULT",
        "live_api_calls_max": 0,
    }


def run_query(
    question: str,
    stream: str,
    config_path: Path,
    *,
    mock_generation: bool = False,
    approved_max_llm_calls: Optional[int] = None,
) -> dict[str, Any]:
    """Run a real M3 retrieval; call M4 only if the request is explicitly approved."""
    from src.retrieval import load_backend, retrieve, to_generation_chunks

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be nonempty")
    if not isinstance(stream, str) or stream.upper() not in ("A", "B"):
        raise ValueError("stream must be A or B")
    if mock_generation and approved_max_llm_calls is not None:
        raise ValueError("Do not combine synthetic mock mode with live API approval")
    if approved_max_llm_calls is not None and (
        type(approved_max_llm_calls) is not int or approved_max_llm_calls < 1
    ):
        raise ValueError("approved_max_llm_calls must be a positive integer")

    config = _load_config(config_path)
    retrieval_config = config.get("retrieval", {}) or {}
    generation_config = config.get("generation", {}) or {}
    if not isinstance(retrieval_config, Mapping) or not isinstance(generation_config, Mapping):
        raise ValueError("retrieval/generation config must be mapping objects")
    top_k = retrieval_config.get("top_k", 5)
    retry_limit = generation_config.get("retry_limit", 0)
    max_tokens = generation_config.get("max_tokens", 512)
    temperature = generation_config.get("temperature", 0)
    provider = generation_config.get("provider")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("retrieval.top_k must be a positive integer")
    if type(retry_limit) is not int or retry_limit not in (0, 1, 2):
        raise ValueError("generation.retry_limit must be 0, 1 or 2")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("generation.max_tokens must be a positive integer")
    if (isinstance(temperature, bool) or not isinstance(temperature, Real)
            or not math.isfinite(float(temperature))):
        raise ValueError("generation.temperature must be a finite number")
    if provider is not None and (not isinstance(provider, str) or not provider.strip()):
        raise ValueError("generation.provider must be a nonempty string or null")
    if type(mock_generation) is not bool:
        raise ValueError("mock_generation must be boolean")

    backend = None
    try:
        backend = load_backend("src.m2_adapter:create_backend", config)
        hits = retrieve(
            question.strip(), stream.upper(), top_k=top_k,
            backend=backend, config=config,
        )
    except Exception as exc:
        return _retrieval_failure(question, stream.upper(), exc)
    finally:
        if backend is not None:
            close = getattr(backend, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:
                    print(f"M3 warning: backend cleanup failed ({type(exc).__name__})",
                          file=sys.stderr)

    try:
        generation_chunks = to_generation_chunks(hits)
    except Exception as exc:
        return _retrieval_failure(question, stream.upper(), exc)

    max_calls = retry_limit + 1 if generation_chunks else 0
    payload: dict[str, Any] = {
        "question": question,
        "stream": stream.upper(),
        "top_k": top_k,
        "retrieval_status": "ok",
        "retrieved": hits,
        "generation_chunks": generation_chunks,
        "live_api_calls_max": max_calls,
        "retry_limit": retry_limit,
    }

    if not generation_chunks:
        # M4 defines this no-evidence response, but no import/network is needed.
        payload.update({
            "status": "insufficient_evidence",
            "generation": {
                "answer": "No evidence was retrieved.",
                "claims": [],
                "citations": [],
                "status": "insufficient_evidence",
                "attempts": 0,
            },
            "result_use": "REAL_RETRIEVAL_LOCAL_NO_EVIDENCE",
        })
        return payload

    # Retrieval-only is a useful real result even if M4 is on another PR.
    if not mock_generation and approved_max_llm_calls != max_calls:
        payload.update({
            "status": "approval_required",
            "generation": None,
            "result_use": "REAL_RETRIEVAL_ONLY_NO_LLM_CALL",
        })
        return payload

    try:
        from src.generate import answer
    except ImportError as exc:
        payload.update({
            "status": "generation_error",
            "generation": None,
            "generation_error_type": type(exc).__name__,
            "result_use": "M4_NOT_YET_MERGED",
        })
        return payload

    try:
        if mock_generation:
            generation = answer(
                question, generation_chunks,
                completion=_mock_completion, retry_limit=0,
            )
            result_use = "SYNTHETIC_NOT_FOR_REPORT"
        else:
            generation = answer(
                question, generation_chunks,
                retry_limit=retry_limit,
                provider=provider,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            result_use = "REAL_GENERATION_REQUIRES_HUMAN_REVIEW"
    except Exception as exc:
        payload.update({
            "status": "generation_error",
            "generation": None,
            "generation_error_type": type(exc).__name__,
            "result_use": "NOT_A_GENERATION_RESULT",
        })
        return payload

    if not isinstance(generation, Mapping):
        payload.update({
            "status": "generation_error",
            "generation": None,
            "generation_error_code": "invalid_m4_response",
            "result_use": "NOT_A_GENERATION_RESULT",
        })
        return payload

    generation_status = str(generation.get("status", "error"))
    if generation_status == "error":
        result_use = "REAL_GENERATION_ERROR" if not mock_generation else "SYNTHETIC_GENERATION_ERROR"
    payload.update({
        "status": generation_status,
        "generation": dict(generation),
        "generation_attempts": generation.get("attempts", 0),
        "result_use": result_use,
    })
    if generation_status == "error":
        # M4's error_code is deliberately categorical; never expose raw API bodies.
        payload["generation_error_code"] = generation.get("error_code", "generation_error")
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="M3 retrieval + explicitly approved M4 generation")
    parser.add_argument("--stream", choices=("A", "B"), default="A")
    parser.add_argument("--query", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mock-generation", action="store_true",
                        help="explicitly synthetic M4 contract test; NEVER for experiment results")
    parser.add_argument("--approved-max-llm-calls", type=int, default=None,
                        help="required explicit live LLM call bound (retry_limit + 1)")
    args = parser.parse_args(argv)
    try:
        result = run_query(
            args.query, args.stream, Path(args.config),
            mock_generation=args.mock_generation,
            approved_max_llm_calls=args.approved_max_llm_calls,
        )
    except Exception as exc:
        print(json.dumps({
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
        }, ensure_ascii=False, indent=2))
        return 2
    if result["status"] == "approval_required":
        print(
            f"Retrieval-only: no LLM call made. This query would permit at most "
            f"{result['live_api_calls_max']} API calls with explicit approval.",
            file=sys.stderr,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result["status"] in ("retrieval_error", "generation_error", "error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
