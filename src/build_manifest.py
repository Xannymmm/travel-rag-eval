
import csv
import json

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

OUTPUT_PATH = PROJECT_ROOT / "data" / "manifest.csv"


DOC_IDS = ["DOC01", "DOC02", "DOC03", "DOC04"]


def main():

    rows = []

    for doc_id in DOC_IDS:

        stats_path = CLEAN_DIR / f"{doc_id}_clean_stats.json"

        if not stats_path.exists():
            raise FileNotFoundError(stats_path)

        stats = json.loads(
            stats_path.read_text(encoding="utf-8")
        )

        raw_metadata_path = (
            RAW_DIR / f"{doc_id.lower()}_metadata.json"
        )

        if not raw_metadata_path.exists():
            raise FileNotFoundError(raw_metadata_path)

        metadata = json.loads(
            raw_metadata_path.read_text(encoding="utf-8")
        )

        blocks = stats.get("content_blocks", {})

        row = {
            "doc_id": doc_id,
            "title": stats.get("title", ""),
            "source": stats.get("source", ""),
            "page_title": metadata.get("page_title", ""),
            "page_id": metadata.get("page_id", ""),
            "revision_id": stats.get("revision_id", ""),
            "source_url": stats.get("source_url", ""),
            "license": stats.get("license", ""),
            "raw_file": stats.get("raw_file", ""),
            "raw_size_bytes": stats.get("original_html_bytes", ""),
            "raw_sha256": stats.get("raw_sha256", ""),
            "clean_file": stats.get("output_file", ""),
            "cleaned_characters": stats.get("cleaned_characters", ""),
            "headings": blocks.get("headings", 0),
            "paragraphs": blocks.get("paragraphs", 0),
            "lists": blocks.get("lists", 0),
            "tables": blocks.get("tables", 0),
            "cleaning_method": stats.get("cleaning_method", "")
        }

        rows.append(row)

    if len(rows) != len(DOC_IDS):
        raise RuntimeError("Manifest document count mismatch.")

    fieldnames = list(rows[0].keys())

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    print("=" * 60)
    print("MANIFEST GENERATION")
    print("=" * 60)

    print("Documents:", len(rows))
    print("Output:", OUTPUT_PATH)

    for row in rows:
        print(
            row["doc_id"],
            "|",
            row["title"],
            "|",
            row["cleaned_characters"],
            "characters"
        )

    print("\nManifest generated successfully.")


if __name__ == "__main__":
    main()
