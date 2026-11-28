"""M4 provisional generation contract; Python 3.10+, standard library only."""
import json
import math
import os
import re
import socket
import ssl
from numbers import Real
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request
from urllib.parse import urlparse

PROMPT = Path(__file__).resolve().parents[1] / "prompts" / "answer_v1.txt"
ID = re.compile(r"^[A-Za-z0-9_.-]+$")


def failure(code, attempts=0):
    # Never expose server bodies, credentials or raw exceptions to callers.
    return {"answer": "Generation failed.", "citations": [], "claims": [],
            "status": "error", "error_code": code, "attempts": attempts}


def safe_api_error_code(exc):
    """Classify transport failures without exposing endpoint, headers, or body."""
    if isinstance(exc, HTTPError):
        return "http_{}".format(exc.code)
    if isinstance(exc, ssl.SSLError):
        return "tls_error"
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return "timeout"
    if isinstance(exc, URLError):
        reason = exc.reason
        if isinstance(reason, ssl.SSLError):
            return "tls_error"
        if isinstance(reason, (socket.timeout, TimeoutError)):
            return "timeout"
        return "network_error"
    if isinstance(exc, json.JSONDecodeError):
        return "invalid_api_json"
    if isinstance(exc, KeyError):
        return "invalid_api_response"
    if isinstance(exc, RuntimeError) and str(exc) == "Incomplete completion":
        return "incomplete_response"
    if isinstance(exc, RuntimeError) and str(exc) == "HTTPS required":
        return "endpoint_scheme_error"
    return "api_error"


def chat_completion(messages, provider=None, max_tokens=512, temperature=0):
    """Explicitly configured Chat Completions endpoint; no default paid service."""
    endpoint = os.environ.get("LLM_API_URL", "")
    model = os.environ.get("LLM_MODEL", "")
    key = os.environ.get("LLM_API_KEY", "")
    if not (endpoint and model and key):
        raise RuntimeError("Missing configuration")
    if urlparse(endpoint).scheme != "https":
        raise RuntimeError("HTTPS required")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    if (isinstance(temperature, bool) or not isinstance(temperature, Real)
            or not math.isfinite(float(temperature))):
        raise ValueError("temperature must be a finite number")
    payload = {"model": model, "messages": messages, "temperature": float(temperature),
               "max_tokens": max_tokens, "stream": False}
    if str(provider or "").lower() == "deepseek" or endpoint == "https://api.deepseek.com/chat/completions":
        payload["thinking"] = {"type": "disabled"}
        payload["response_format"] = {"type": "json_object"}
        # Flash non-thinking temperature is fixed by the provider.
        payload.pop("temperature", None)
    request = Request(endpoint, data=json.dumps(payload).encode(), headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json"})
    # Reject redirects rather than forward the Authorization header elsewhere.
    from urllib.request import HTTPRedirectHandler, build_opener
    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    with build_opener(NoRedirect()).open(request, timeout=30) as response:
        result = json.load(response)
    choice = result["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise RuntimeError("Incomplete completion")
    return choice["message"]["content"]


def validate(raw, allowed):
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError("Expected object")
    status = result.get("status")
    claims = result.get("claims")
    if status == "insufficient_evidence":
        if claims != []:
            raise ValueError("Refusal must not contain claims")
        # Use a fixed refusal so unvalidated model prose cannot assert facts.
        return {"answer": "The supplied evidence is insufficient to answer this question.",
                "claims": [], "citations": [], "status": status}
    if status != "answered" or not isinstance(claims, list) or not claims:
        raise ValueError("Invalid status or claims")
    citations, rendered = [], []
    for claim in claims:
        text = claim["text"]
        refs = claim["citations"]
        if not isinstance(text, str) or not text.strip() or "[" in text or "]" in text:
            raise ValueError("Invalid claim text")
        if not isinstance(refs, list) or not refs:
            raise ValueError("Uncited claim")
        tags = []
        for ref in refs:
            pair = (ref["doc_id"], ref["chunk_id"])
            if pair not in allowed:
                raise ValueError("Citation outside retrieval")
            clean = {"doc_id": pair[0], "chunk_id": pair[1]}
            if clean not in citations:
                citations.append(clean)
            tags.append(f"[{pair[0]}:{pair[1]}]")
        rendered.append(text.strip() + " " + " ".join(tags))
    return {"answer": "\n".join(rendered), "claims": claims,
            "citations": citations, "status": "answered"}


def answer(question, retrieved_chunks, *, completion=None, retry_limit=2,
           provider=None, max_tokens=512, temperature=0):
    """Return answer/citations/status. retries apply only to invalid model output.

    completion(messages)->str is injectable for offline contract testing.
    No API/network retry is performed: failures remain distinct from no evidence.
    """
    if not isinstance(question, str) or not question.strip():
        return failure("invalid_input")
    if isinstance(retry_limit, bool) or not isinstance(retry_limit, int) or not 0 <= retry_limit <= 2:
        return failure("invalid_input")
    if type(max_tokens) is not int or max_tokens < 1:
        return failure("invalid_input")
    if (isinstance(temperature, bool) or not isinstance(temperature, Real)
            or not math.isfinite(float(temperature))):
        return failure("invalid_input")
    if not isinstance(retrieved_chunks, list):
        return failure("invalid_input")
    allowed, chunks = set(), []
    for chunk in retrieved_chunks:
        if not isinstance(chunk, dict):
            return failure("invalid_input")
        if not all(isinstance(chunk.get(k), str) and chunk[k].strip()
                   for k in ("doc_id", "chunk_id", "text")):
            return failure("invalid_input")
        pair = (chunk["doc_id"], chunk["chunk_id"])
        if not all(ID.fullmatch(i) for i in pair) or pair in allowed:
            return failure("invalid_input")
        allowed.add(pair)
        chunks.append({k: chunk[k] for k in ("doc_id", "chunk_id", "text")})
    if not chunks:
        return {"answer": "No evidence was retrieved.", "claims": [], "citations": [],
                "status": "insufficient_evidence", "attempts": 0}
    if completion is None and not all(os.environ.get(k) for k in
            ("LLM_API_URL", "LLM_MODEL", "LLM_API_KEY")):
        return failure("configuration_error")
    try:
        prompt = PROMPT.read_text(encoding="utf-8")
    except OSError:
        return failure("prompt_error")
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content":
        json.dumps({"question": question, "retrieved_chunks": chunks}, ensure_ascii=False)}]
    call = completion or (lambda request_messages: chat_completion(
        request_messages, provider=provider, max_tokens=max_tokens,
        temperature=temperature))
    for attempt in range(1, retry_limit + 2):
        try:
            raw = call(messages)
        except Exception as exc:
            return failure(safe_api_error_code(exc), attempt)
        try:
            result = validate(raw, allowed)
            result["attempts"] = attempt
            return result
        except (ValueError, TypeError, KeyError, IndexError):
            # Do not feed invalid model text back as instructions.
            if attempt <= retry_limit:
                messages.append({"role": "user", "content":
                    "Previous output failed validation. Return the required JSON with cited claims or insufficient_evidence."})
    return failure("invalid_model_output", retry_limit + 1)
