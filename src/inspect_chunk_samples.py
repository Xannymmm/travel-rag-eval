
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FILES = {
    "A": ROOT / "data/chunks/A.jsonl",
    "B": ROOT / "data/chunks/B.jsonl"
}


def inspect_file(strategy, path):

    print("\n" + "=" * 60)
    print("STRATEGY", strategy)
    print("=" * 60)

    with path.open("r", encoding="utf-8") as file:
        first = json.loads(file.readline())

    print("Fields:", list(first.keys()))
    print("ID:", first["chunk_id"])
    print("Document:", first["doc_id"])
    print("Section:", first["location"])
    print("Source:", first["source"])
    print("Character count:", first["char_count"])

    print("\nText preview:")
    print(first["text"][:600])

    assert first["text"].strip()
    assert first["chunk_id"]
    assert first["doc_id"]
    assert first["source"]
    assert first["location"]

    print("\nInterface check: PASS")


if __name__ == "__main__":

    for strategy, path in FILES.items():
        inspect_file(strategy, path)
