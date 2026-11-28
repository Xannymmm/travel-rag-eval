
import json
import re
import hashlib

from pathlib import Path
from bs4 import BeautifulSoup


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)


SOURCES = [
    {
        "doc_id": "DOC01",
        "title": "Hong Kong",
        "raw_file": "doc01_wikivoyage_hong_kong.html",
        "metadata_file": "doc01_metadata.json"
    },
    {
        "doc_id": "DOC02",
        "title": "Kowloon",
        "raw_file": "doc02_wikivoyage.html",
        "metadata_file": "doc02_metadata.json"
    },
    {
        "doc_id": "DOC03",
        "title": "New Territories",
        "raw_file": "doc03_wikivoyage.html",
        "metadata_file": "doc03_metadata.json"
    },
    {
        "doc_id": "DOC04",
        "title": "Lantau Island",
        "raw_file": "doc04_wikivoyage.html",
        "metadata_file": "doc04_metadata.json"
    }
]


REMOVE_SELECTORS = [
    "script",
    "style",
    "noscript",
    ".mw-editsection",
    ".reference",
    ".mw-cite-backlink",
    ".mw-references-wrap",
    ".references",
    ".reflist",
    ".toc",
    ".navbox",
    ".vertical-navbox",
    ".metadata",
    ".noprint",
    ".mw-jump-link",
    ".mapframe",
    ".maplink",
    ".gallery",
    ".thumb",
    ".catlinks",
    ".printfooter",
    ".mw-kartographer-map",
    "table.routeBox"
]


BLOCK_TAGS = [
    "h1", "h2", "h3", "h4", "h5", "h6",
    "p", "ul", "ol", "dl", "table"
]


def normalize_text(text):
    """Normalize whitespace and punctuation."""

    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)

    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([\(\[\{])\s+", r"\1", text)
    text = re.sub(r"\s+([\)\]\}])", r"\1", text)

    return text.strip()


def extract_list(element):

    lines = []

    for item in element.find_all("li", recursive=False):

        text = normalize_text(
            item.get_text(" ", strip=True)
        )

        if text:
            lines.append("- " + text)

    return lines


def extract_table(element):

    lines = []

    for row in element.find_all("tr"):

        cells = row.find_all(
            ["th", "td"],
            recursive=False
        )

        values = [
            normalize_text(cell.get_text(" ", strip=True))
            for cell in cells
        ]

        values = [value for value in values if value]

        if values:
            lines.append(" | ".join(values))

    return lines


def clean_document(source):

    doc_id = source["doc_id"]

    raw_path = RAW_DIR / source["raw_file"]
    metadata_path = RAW_DIR / source["metadata_file"]

    output_path = CLEAN_DIR / f"{doc_id}.txt"
    stats_path = CLEAN_DIR / f"{doc_id}_clean_stats.json"

    print("\n" + "=" * 65)
    print("Cleaning:", doc_id, "-", source["title"])
    print("=" * 65)

    # 1. Load original HTML
    html_bytes = raw_path.read_bytes()

    soup = BeautifulSoup(
        html_bytes,
        "html.parser"
    )

    # 2. Locate main article content
    content = soup.select_one(
        "#mw-content-text .mw-parser-output"
    )

    if content is None:
        content = soup.select_one(".mw-parser-output")

    if content is None:
        raise RuntimeError(
            f"Main content not found: {doc_id}"
        )

    # 3. Remove irrelevant HTML elements
    for selector in REMOVE_SELECTORS:

        for element in content.select(selector):
            element.decompose()

    # 4. Extract content blocks
    output = []

    counts = {
        "headings": 0,
        "paragraphs": 0,
        "lists": 0,
        "tables": 0
    }

    for element in content.find_all(BLOCK_TAGS):

        # Avoid duplicate extraction of nested blocks
        if element.find_parent(BLOCK_TAGS):
            continue

        if element.name in [
            "h1", "h2", "h3", "h4", "h5", "h6"
        ]:

            title = normalize_text(
                element.get_text(" ", strip=True)
            )

            if title:
                level = int(element.name[1])

                output.append(
                    "\n" + "#" * level + " " + title
                )

                counts["headings"] += 1

        elif element.name == "p":

            text = normalize_text(
                element.get_text(" ", strip=True)
            )

            if text:
                output.append(text)
                counts["paragraphs"] += 1

        elif element.name in ["ul", "ol"]:

            lines = extract_list(element)

            if lines:
                output.extend(lines)
                counts["lists"] += 1

        elif element.name == "dl":

            text = normalize_text(
                element.get_text(" ", strip=True)
            )

            if text:
                output.append(text)

        elif element.name == "table":

            lines = extract_table(element)

            if lines:
                output.extend(lines)
                counts["tables"] += 1

    # 5. Assemble clean document
    clean_text = "\n\n".join(output)

    clean_text = re.sub(
        r"\n{3,}",
        "\n\n",
        clean_text
    )

    clean_text = clean_text.strip()

    if len(clean_text) < 1000:
        raise RuntimeError(
            f"Cleaned document is unexpectedly short: {doc_id}"
        )

    # 6. Save clean text
    output_path.write_text(
        clean_text,
        encoding="utf-8"
    )

    # 7. Load source metadata
    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    # 8. Record cleaning statistics
    stats = {
        "doc_id": doc_id,
        "title": source["title"],
        "source": "Wikivoyage",
        "revision_id": metadata.get("revision_id"),
        "source_url": metadata.get("source_url"),
        "license": metadata.get("license"),
        "raw_file": source["raw_file"],
        "raw_sha256": hashlib.sha256(
            html_bytes
        ).hexdigest(),
        "original_html_bytes": len(html_bytes),
        "cleaned_characters": len(clean_text),
        "content_blocks": counts,
        "cleaning_method": "BeautifulSoup HTML extraction",
        "output_file": str(
            output_path.relative_to(PROJECT_ROOT)
        )
    }

    stats_path.write_text(
        json.dumps(
            stats,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # 9. Print results
    print("Headings:", counts["headings"])
    print("Paragraphs:", counts["paragraphs"])
    print("Lists:", counts["lists"])
    print("Tables:", counts["tables"])

    print("Original HTML bytes:", len(html_bytes))
    print("Cleaned characters:", len(clean_text))

    print("Output:", output_path.name)

    print("\nFirst 300 characters:")
    print(clean_text[:300])

    return stats


def main():

    print("=" * 65)
    print("CS5481 M1 - UNIFIED DATA CLEANING")
    print("=" * 65)

    results = []

    for source in SOURCES:

        try:
            stats = clean_document(source)
            results.append(stats)

        except Exception as error:
            print("\nFAILED:", source["doc_id"])
            print("Reason:", error)

    print("\n" + "=" * 65)
    print("CLEANING SUMMARY")
    print("=" * 65)

    print("Successful documents:", len(results))
    print("Total documents:", len(SOURCES))

    total_characters = sum(
        item["cleaned_characters"]
        for item in results
    )

    print("Total cleaned characters:", total_characters)

    for item in results:
        print(
            item["doc_id"],
            "|",
            item["title"],
            "|",
            item["cleaned_characters"],
            "characters"
        )


if __name__ == "__main__":
    main()
