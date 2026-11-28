"""Local DeepSeek launcher. --check reads Keychain only; never calls the API."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.credentials import keychain_password
from src.generate import answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--input', type=Path, help='JSON: question and retrieved_chunks')
    args = parser.parse_args()
    if not args.check and args.input is None:
        parser.error('Choose --check or --input PATH')
    try:
        profile = json.loads((ROOT / '.env.deepseek.json').read_text())
        key = keychain_password(profile['keychain_service'], profile['keychain_account'])
    except (OSError, ValueError, KeyError, RuntimeError):
        print('Keychain configuration/read failed; no API request made.', file=sys.stderr)
        return 1
    if args.check:
        print('Keychain read successful. Key not displayed; no API request made.')
        return 0
    try:
        data = json.loads(args.input.read_text())
        question, chunks = data['question'], data['retrieved_chunks']
    except (OSError, ValueError, KeyError, TypeError):
        print('Invalid input JSON; no API request made.', file=sys.stderr)
        return 1
    # Fixed official destination: never send the Keychain key to a profile URL.
    os.environ['LLM_API_URL'] = 'https://api.deepseek.com/chat/completions'
    os.environ['LLM_MODEL'] = 'deepseek-flash'
    os.environ['LLM_API_KEY'] = key
    try:
        result = answer(question, chunks, retry_limit=0)
    finally:
        os.environ.pop('LLM_API_KEY', None)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(result['status'] == 'error')


if __name__ == '__main__':
    raise SystemExit(main())
