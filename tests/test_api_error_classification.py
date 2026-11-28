"""M4 API failure classification and shared-config regression tests (offline only)."""
import json
import socket
import ssl
import unittest
from urllib.error import HTTPError, URLError
from unittest.mock import patch

from src.generate import answer, safe_api_error_code

CHUNKS = [{"doc_id": "DOC01", "chunk_id": "DOC01_A_0001", "text": "Source evidence."}]
GOOD = json.dumps({
    "status": "answered",
    "claims": [{
        "text": "Source evidence.",
        "citations": [{"doc_id": "DOC01", "chunk_id": "DOC01_A_0001"}],
    }],
})


class ApiErrorClassificationTests(unittest.TestCase):
    def test_http_error_exposes_only_status_code(self):
        exc = HTTPError("https://private.example/secret", 429, "private body", {}, None)
        self.assertEqual(safe_api_error_code(exc), "http_429")

    def test_timeout_and_tls_categories(self):
        self.assertEqual(safe_api_error_code(socket.timeout("private")), "timeout")
        self.assertEqual(safe_api_error_code(URLError(socket.timeout("private"))), "timeout")
        self.assertEqual(safe_api_error_code(ssl.SSLError("private")), "tls_error")

    def test_network_and_response_categories(self):
        self.assertEqual(safe_api_error_code(URLError("private DNS detail")), "network_error")
        self.assertEqual(safe_api_error_code(json.JSONDecodeError("private", "{", 0)),
                         "invalid_api_json")
        self.assertEqual(safe_api_error_code(KeyError("private")), "invalid_api_response")
        self.assertEqual(safe_api_error_code(RuntimeError("Incomplete completion")),
                         "incomplete_response")
        self.assertEqual(safe_api_error_code(RuntimeError("HTTPS required")),
                         "endpoint_scheme_error")

    def test_answer_returns_sanitized_http_error_without_response_body(self):
        def broken(_):
            raise HTTPError("https://private.example/secret", 503, "SECRET_BODY", {}, None)
        result = answer("Question?", CHUNKS, completion=broken, retry_limit=0)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_code"], "http_503")
        self.assertEqual(result["attempts"], 1)
        self.assertNotIn("SECRET_BODY", json.dumps(result))
        self.assertNotIn("private.example", json.dumps(result))

    def test_answer_returns_timeout_category(self):
        result = answer(
            "Question?", CHUNKS,
            completion=lambda _: (_ for _ in ()).throw(socket.timeout("secret")),
            retry_limit=0,
        )
        self.assertEqual(result["error_code"], "timeout")
        self.assertNotIn("secret", json.dumps(result))

    @patch.dict("os.environ", {
        "LLM_API_URL": "https://api.deepseek.com/chat/completions",
        "LLM_MODEL": "deepseek-flash",
        "LLM_API_KEY": "test-only",
    }, clear=True)
    @patch("src.generate.chat_completion", return_value=GOOD)
    def test_answer_forwards_provider_and_generation_limits(self, completion):
        result = answer(
            "Question?", CHUNKS, retry_limit=0, provider="deepseek",
            max_tokens=777, temperature=0.4,
        )
        self.assertEqual(result["status"], "answered")
        completion.assert_called_once()
        self.assertEqual(completion.call_args.kwargs, {
            "provider": "deepseek", "max_tokens": 777, "temperature": 0.4,
        })

    def test_bool_retry_limit_is_rejected(self):
        result = answer("Question?", CHUNKS, completion=lambda _: GOOD, retry_limit=True)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_code"], "invalid_input")

    def test_invalid_generation_limits_do_not_call_completion(self):
        for kwargs in ({"max_tokens": 0}, {"temperature": float("nan")}):
            result = answer(
                "Question?", CHUNKS,
                completion=lambda _: self.fail("invalid config called completion"),
                **kwargs,
            )
            self.assertEqual(result["error_code"], "invalid_input")


if __name__ == "__main__":
    unittest.main()
