
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent

CHUNK_DIR = ROOT / "data" / "chunks"
CLEAN_DIR = ROOT / "data" / "clean"

CONFIG = {
    "A": 800,
    "B": 1600
}


def validate_strategy(strategy, target):

    path = CHUNK_DIR / f"{strategy}.jsonl"

    print("\n" + "=" * 60)
    print(f"VALIDATING STRATEGY {strategy}")
    print("=" * 60)

    chunks = []

    with path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, 1):

            try:
                chunks.append(json.loads(line))
            except json.JSONDecodeError as error:
                print("Invalid JSON at line:", line_number)
                print(error)
                return

    required_fields = [
        "chunk_id",
        "doc_id",
        "chunk_index",
        "text",
        "source",
        "location",
        "strategy_id",
        "start_char",
        "end_char",
        "char_count"
    ]

    errors = []

    ids = [chunk["chunk_id"] for chunk in chunks]

    if len(ids) != len(set(ids)):
        errors.append("Duplicate chunk IDs found.")

    for index, chunk in enumerate(chunks):

        for field in required_fields:
            if field not in chunk:
                errors.append(
                    f"Missing field {field}: {index}"
                )

        if not chunk.get("text", "").strip():
            errors.append(f"Empty text: {index}")
            continue

        if len(chunk["text"]) != chunk["char_count"]:
            errors.append(
                f"Character count mismatch: {chunk['chunk_id']}"
            )

        if chunk["char_count"] > target:
            errors.append(
                f"Chunk exceeds target: {chunk['chunk_id']}"
            )

        if chunk["strategy_id"] != strategy:
            errors.append(
                f"Wrong strategy ID: {chunk['chunk_id']}"
            )

        if chunk["end_char"] <= chunk["start_char"]:
            errors.append(
                f"Invalid offsets: {chunk['chunk_id']}"
            )

    print("Total chunks:", len(chunks))

    print("\nDocument distribution:")

    distribution = Counter(
        chunk["doc_id"] for chunk in chunks
    )

    for doc_id, count in sorted(distribution.items()):
        print(doc_id, ":", count)

    print("\nAverage characters:", round(
        sum(c["char_count"] for c in chunks) / max(len(chunks), 1),
        2
    ))

    print("Minimum characters:", min(
        (c["char_count"] for c in chunks),
        default=0
    ))

    print("Maximum characters:", max(
        (c["char_count"] for c in chunks),
        default=0
    ))

    print("\nSection examples:")

    for chunk in chunks[:5]:
        print(
            chunk["chunk_id"],
            "|",
            chunk["location"]
        )

    # Check source offset correspondence
    offset_errors = 0

    for chunk in chunks:

        doc_id = chunk["doc_id"]

        clean_path = CLEAN_DIR / f"{doc_id}.txt"

        original = clean_path.read_text(
            encoding="utf-8"
        )

        start = chunk["start_char"]
        end = chunk["end_char"]

        source_text = original[start:end].strip()

        if source_text != chunk["text"]:
            offset_errors += 1

    print("\nOffset correspondence errors:", offset_errors)

    print("\nValidation errors:", len(errors))

    for error in errors[:20]:
        print("-", error)

    if not errors and offset_errors == 0:
        print("\nRESULT: PASS")
    else:
        print("\nRESULT: NEEDS REVIEW")


def main():

    for strategy, target in CONFIG.items():
        validate_strategy(strategy, target)


if __name__ == "__main__":
    main()
