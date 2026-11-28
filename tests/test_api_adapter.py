"""API transport contract checks: fake credentials, no network or Keychain."""
import json
import os
import unittest
from unittest.mock import MagicMock, patch
from src.generate import chat_completion, answer

ENV = {"LLM_API_URL": "https://api.deepseek.com/chat/completions",
       "LLM_MODEL": "deepseek-flash", "LLM_API_KEY": "test-fixture-only"}
MESSAGES = [{"role": "system", "content": "Return JSON."}]

class AdapterTests(unittest.TestCase):
    @patch.dict(os.environ, ENV, clear=True)
    @patch('urllib.request.build_opener')
    def test_payload_and_response(self, build):
        response = MagicMock()
        response.read.return_value = json.dumps({"choices": [{"finish_reason": "stop",
            "message": {"content": '{"status":"insufficient_evidence","claims":[]}'}}]}).encode()
        build.return_value.open.return_value.__enter__.return_value = response
        raw = chat_completion(MESSAGES)
        self.assertEqual(json.loads(raw)['status'], 'insufficient_evidence')
        args, kwargs = build.return_value.open.call_args
        request = args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, ENV['LLM_API_URL'])
        self.assertEqual(payload['messages'], MESSAGES)
        self.assertEqual(payload['thinking'], {'type':'disabled'})
        self.assertEqual(payload['response_format'], {'type':'json_object'})
        self.assertEqual(payload['max_tokens'], 512)
        self.assertFalse(payload['stream'])
        self.assertEqual(kwargs['timeout'], 30)
        self.assertNotIn(ENV['LLM_API_KEY'], request.data.decode())
        self.assertIsNone(build.call_args.args[0].redirect_request(None,None,None,None,None,None))

    @patch.dict(os.environ, ENV, clear=True)
    @patch('urllib.request.build_opener')
    def test_truncated_response_not_accepted(self, build):
        response = MagicMock()
        response.read.return_value = b'{"choices":[{"finish_reason":"length","message":{"content":"{}"}}]}'
        build.return_value.open.return_value.__enter__.return_value = response
        with self.assertRaises(RuntimeError):
            chat_completion(MESSAGES)

    @patch.dict(os.environ, {}, clear=True)
    @patch('urllib.request.build_opener')
    def test_missing_configuration_no_network(self, build):
        result = answer('Question?', [{'doc_id':'d','chunk_id':'c','text':'Evidence.'}])
        self.assertEqual(result['error_code'], 'configuration_error')
        build.assert_not_called()

    @patch.dict(os.environ, dict(ENV, LLM_API_URL='http://api.deepseek.com/chat/completions'), clear=True)
    @patch('urllib.request.build_opener')
    def test_insecure_endpoint_not_sent(self, build):
        with self.assertRaises(RuntimeError):
            chat_completion(MESSAGES)
        build.assert_not_called()
