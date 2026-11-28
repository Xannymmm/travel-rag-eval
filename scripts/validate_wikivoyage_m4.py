"""Five paid development calls with frozen Wikivoyage excerpts, no retrieval."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
ROOT = Path(__file__).resolve().parents[1]

def main():
    target = ROOT / 'examples/wikivoyage_m4_live_v1.jsonl'
    if target.exists():
        raise RuntimeError('Results exist; no API requests made. Preserve previous run first.')
    fixture_path = ROOT / 'examples/wikivoyage_m4_fixture_v1.json'
    questions_path = ROOT / 'examples/wikivoyage_m4_questions_v1.jsonl'
    cases = [json.loads(line) for line in questions_path.read_text().splitlines()]
    with target.open('x') as output:
        for case in cases:
            started = time.monotonic()
            with tempfile.TemporaryDirectory(prefix='m4-wv-') as tmp:
                inp = Path(tmp) / 'input.json'
                inp.write_text(json.dumps({'question':case['question'], 'retrieved_chunks':case['retrieved_chunks']}))
                try:
                    run = subprocess.run([sys.executable, str(ROOT/'scripts/run_deepseek.py'), '--input', str(inp)], capture_output=True, text=True, timeout=100)
                    result = json.loads(run.stdout)
                except (subprocess.TimeoutExpired, ValueError):
                    result = {'status':'error','error_code':'launcher_failure'}
            cited = {c['chunk_id'] for c in result.get('citations',[])}
            passed = result.get('status') == case['expected_status'] and set(case['gold_chunk_ids']) <= cited
            record = {'qid':case['qid'],'timestamp_utc':datetime.now(timezone.utc).isoformat(),'live_api':True,'synthetic_evidence':False,'retrieval_used':False,'model_requested':'deepseek-flash','thinking':'disabled','max_tokens':512,'prompt_version':'answer_v1','prompt_sha256':hashlib.sha256((ROOT/'prompts/answer_v1.txt').read_bytes()).hexdigest(),'fixture_sha256':hashlib.sha256(fixture_path.read_bytes()).hexdigest(),'question_set_sha256':hashlib.sha256(questions_path.read_bytes()).hexdigest(),'retry_limit':0,'question':case['question'],'expected_status':case['expected_status'],'elapsed_seconds':round(time.monotonic()-started,2),'result':result,'status_and_gold_citation_passed':passed,'semantic_review':'pending'}
            output.write(json.dumps(record,ensure_ascii=False)+'\n');output.flush()
            print(case['qid']+': '+result.get('status','unknown')+'; status/citation check='+str(passed),flush=True)
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
