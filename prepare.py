
import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent

CLEAN_DIR = ROOT / "data" / "clean"
CHUNK_DIR = ROOT / "data" / "chunks"
MANIFEST = ROOT / "data" / "manifest.csv"

CHUNK_DIR.mkdir(parents=True, exist_ok=True)

STRATEGIES = {
    "A": {
        "chunk_size": 800,
        "overlap": 100
    },
    "B": {
        "chunk_size": 1600,
        "overlap": 100
    }
}


def load_manifest():

    with MANIFEST.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def find_section(text, position):

    section = "Introduction"

    headings = []

    for match in re.finditer(
        r"(?m)^(#{1,6})\s+(.+)$",
        text
    ):
        if match.start() > position:
            break

        headings = [
            item for item in headings
            if item[0] < len(match.group(1))
        ]

        headings.append((
            len(match.group(1)),
            match.group(2).strip()
        ))

    if headings:
        section = " > ".join(
            item[1] for item in headings
        )

    return section


def find_boundary(text, start, target):

    end = min(start + target, len(text))

    if end == len(text):
        return end

    # Prefer paragraph boundaries
    search_start = start + int(target * 0.65)

    candidates = [
        text.rfind("\n\n", search_start, end),
        text.rfind("\n", search_start, end),
        text.rfind(". ", search_start, end),
        text.rfind("! ", search_start, end),
        text.rfind("? ", search_start, end)
    ]

    boundary = max(candidates)

    if boundary > start:
        return boundary + 1

    return end


def split_document(text, target, overlap):

    chunks = []
    start = 0

    while start < len(text):

        end = find_boundary(
            text,
            start,
            target
        )

        chunk_text = text[start:end].strip()

        if chunk_text:

            chunks.append({
                "text": chunk_text,
                "start_char": start,
                "end_char": end
            })

        if end >= len(text):
            break

        # Keep overlap between consecutive chunks
        next_start = max(start + 1, end - overlap)

        # Avoid starting in the middle of a word
        while (
            next_start < end
            and not text[next_start].isspace()
        ):
            next_start += 1

        start = next_start

    return chunks


def build_chunks(documents, strategy_id, config):

    all_chunks = []

    for document in documents:

        doc_id = document["doc_id"]

        clean_path = ROOT / document["clean_file"]

        text = clean_path.read_text(
            encoding="utf-8"
        )

        chunks = split_document(
            text,
            config["chunk_size"],
            config["overlap"]
        )

        for index, chunk in enumerate(chunks):

            start = chunk["start_char"]
            end = chunk["end_char"]

            record = {
                "chunk_id": (
                    f"{doc_id}_{strategy_id}_{index:04d}"
                ),
                "doc_id": doc_id,
                "chunk_index": index,
                "text": chunk["text"],
                "source": document["source_url"],
                "location": find_section(text, start),
                "strategy_id": strategy_id,
                "start_char": start,
                "end_char": end,
                "char_count": len(chunk["text"])
            }

            all_chunks.append(record)

    return all_chunks


def save_jsonl(chunks, path):

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for chunk in chunks:
            file.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False
                ) + "\n"
            )


def main():

    documents = load_manifest()

    if not documents:
        raise RuntimeError("Manifest is empty.")

    print("=" * 60)
    print("CS5481 M1 - A/B CHUNKING")
    print("=" * 60)

    for strategy_id, config in STRATEGIES.items():

        chunks = build_chunks(
            documents,
            strategy_id,
            config
        )

        output_path = (
            CHUNK_DIR / f"{strategy_id}.jsonl"
        )

        save_jsonl(chunks, output_path)

        lengths = [
            item["char_count"]
            for item in chunks
        ]

        print(f"\nStrategy {strategy_id}")
        print("Target size:", config["chunk_size"])
        print("Overlap:", config["overlap"])
        print("Total chunks:", len(chunks))

        if lengths:
            print("Average characters:", round(
                sum(lengths) / len(lengths), 2
            ))
            print("Minimum characters:", min(lengths))
            print("Maximum characters:", max(lengths))

        print("Output:", output_path)

    print("\nA/B chunking completed.")


if __name__ == "__main__":
    main()
