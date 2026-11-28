"""Two real API calls over synthetic evidence; not corpus evaluation."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = [{"doc_id": "smoke_fixture", "chunk_id": "c1",
           "text": "The fictional Demo Museum is located on Demo Island. Its visitor entrance is on Example Street."}]
CASES = [
    ('supported', 'Where is the fictional Demo Museum located?', 'answered'),
    ('insufficient', 'What is the admission price of the fictional Demo Museum?', 'insufficient_evidence'),
]

def main():
    target = ROOT / "examples/generation_live_smoke.jsonl"
    if target.exists():
        raise RuntimeError("Result exists; no API request made. Preserve it before rerunning.")
    records = []
    for name, question, expected in CASES:
        with tempfile.TemporaryDirectory(prefix='m4-smoke-') as tmp:
            path = Path(tmp) / 'input.json'
            path.write_text(json.dumps({'question': question, 'retrieved_chunks': CHUNKS}))
            started = time.monotonic()
            run = subprocess.run([sys.executable, str(ROOT / 'scripts/run_deepseek.py'),
                                  '--input', str(path)], capture_output=True, text=True, timeout=100)
            try:
                result = json.loads(run.stdout)
            except ValueError:
                result = {'status': 'error', 'error_code': 'launcher_failure'}
            passed = result.get('status') == expected
            if name == 'supported':
                passed = passed and result.get('citations') == [{'doc_id': 'smoke_fixture', 'chunk_id': 'c1'}]
            records.append({'case': name, 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
                            'live_api': True, 'synthetic_evidence': True, 'retrieval_used': False,
                            'model_requested': 'deepseek-flash', 'prompt_version': 'answer_v1',
                            'max_tokens': 512, 'thinking': 'disabled', 'retry_limit': 0,
                            'question': question, 'retrieved_chunks': CHUNKS, 'expected_status': expected,
                            'elapsed_seconds': round(time.monotonic() - started, 2),
                            'result': result, 'contract_passed': bool(passed)})
            print(name + ': ' + result.get('status', 'unknown') + '; contract_passed=' + str(bool(passed)), flush=True)
    target.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records))
    return int(not all(row['contract_passed'] for row in records))

if __name__ == '__main__':
    raise SystemExit(main())
