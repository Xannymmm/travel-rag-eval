"""Offline M4 contract checks. All model outputs here are synthetic."""
import json
import unittest
from src.generate import answer

CHUNKS = [{"doc_id": "fixture", "chunk_id": "c1", "text": "The demo museum is on Demo Island."}]
GOOD = {"status": "answered", "claims": [{"text": "The demo museum is on Demo Island.",
        "citations": [{"doc_id": "fixture", "chunk_id": "c1"}]}]}

class GenerationTests(unittest.TestCase):
    def run_case(self, name, chunks, callback, expected, retry_limit=0):
        result = answer("Where is the demo museum?", chunks,
                        completion=callback, retry_limit=retry_limit)
        self.assertEqual(result['status'], expected)
        return result

    def test_supported(self):
        r = self.run_case('supported', CHUNKS, lambda _: json.dumps(GOOD), 'answered')
        self.assertIn('[fixture:c1]', r['answer'])
        self.assertEqual(r['citations'], GOOD['claims'][0]['citations'])

    def test_empty_never_calls_api(self):
        def forbidden(_):
            self.fail('Empty evidence called API')
        r = self.run_case('empty', [], forbidden, 'insufficient_evidence')
        self.assertEqual(r['attempts'], 0)

    def test_insufficient(self):
        self.run_case('insufficient_nonempty', CHUNKS, lambda _: json.dumps({
            'status': 'insufficient_evidence', 'claims': []}), 'insufficient_evidence')

    def test_invalid_reference(self):
        bad = json.loads(json.dumps(GOOD))
        bad['claims'][0]['citations'][0]['chunk_id'] = 'nonexistent'
        r = self.run_case('invalid_citation', CHUNKS, lambda _: json.dumps(bad), 'error')
        self.assertEqual(r['error_code'], 'invalid_model_output')
        self.assertEqual(r['citations'], [])

    def test_api_failure_no_leak(self):
        def broken(_):
            raise RuntimeError('secret sentinel')
        r = self.run_case('api_failure', CHUNKS, broken, 'error')
        self.assertEqual(r['error_code'], 'api_error')
        self.assertNotIn('secret sentinel', json.dumps(r))

    def test_uncited_claim(self):
        bad = {'status': 'answered', 'claims': [{'text': 'Unsupported.', 'citations': []}]}
        self.run_case('uncited_claim', CHUNKS, lambda _: json.dumps(bad), 'error')

    def test_retry_bound_and_recovery(self):
        calls = []
        def invalid(_):
            calls.append(1)
            return 'not JSON'
        r = self.run_case('retry_exhaustion', CHUNKS, invalid, 'error', retry_limit=2)
        self.assertEqual(len(calls), 3)
        self.assertEqual(r['attempts'], 3)
        outputs = iter(['not JSON', json.dumps(GOOD)])
        r = self.run_case('retry_recovery', CHUNKS, lambda _: next(outputs), 'answered', retry_limit=1)
        self.assertEqual(r['attempts'], 2)

    def test_bad_input(self):
        r = answer('question', CHUNKS * 2, completion=lambda _: self.fail('API called'))
        self.assertEqual(r['error_code'], 'invalid_input')

if __name__ == '__main__':
    unittest.main()
