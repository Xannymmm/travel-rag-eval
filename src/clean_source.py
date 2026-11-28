
import json
import re
from pathlib import Path
from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_PATH = (
    PROJECT_ROOT / "data" / "raw"
    / "doc01_wikivoyage_hong_kong.html"
)

CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = CLEAN_DIR / "DOC01.txt"
STATS_PATH = CLEAN_DIR / "DOC01_clean_stats.json"


def normalize_text(text):
    """Normalize whitespace while preserving readable sentences."""

    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([\(\[\{])\s+", r"\1", text)
    text = re.sub(r"\s+([\)\]\}])", r"\1", text)

    return text.strip()


def extract_list(element):
    """Extract list items while avoiding duplicate nested items."""

    lines = []

    for item in element.find_all("li", recursive=False):
        text = normalize_text(item.get_text(" ", strip=True))

        if text:
            lines.append("- " + text)

    return lines


def extract_table(element):
    """Convert an HTML table into readable text rows."""

    lines = []

    for row in element.find_all("tr"):
        cells = row.find_all(["th", "td"], recursive=False)

        values = [
            normalize_text(cell.get_text(" ", strip=True))
            for cell in cells
        ]

        values = [value for value in values if value]

        if values:
            lines.append(" | ".join(values))

    return lines


def clean_source():

    print("=" * 60)
    print("DOC01 DATA CLEANING")
    print("=" * 60)

    # 1. Load original HTML
    html = RAW_PATH.read_bytes()

    soup = BeautifulSoup(html, "html.parser")

    # 2. Locate article content
    content = soup.select_one(
        "#mw-content-text .mw-parser-output"
    )

    if content is None:
        raise RuntimeError("Article content container not found.")

    # 3. Remove irrelevant elements
    remove_selectors = [
        "script",
        "style",
        "noscript",
        ".mw-editsection",
        ".reference",
        ".mw-cite-backlink",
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
        "table.routeBox"
    ]

    for selector in remove_selectors:
        for element in content.select(selector):
            element.decompose()

    # 4. Extract meaningful content blocks
    block_tags = [
        "h1", "h2", "h3", "h4", "h5", "h6",
        "p", "ul", "ol", "dl", "table"
    ]

    output = []

    counts = {
        "headings": 0,
        "paragraphs": 0,
        "lists": 0,
        "tables": 0
    }

    for element in content.find_all(block_tags):

        # Avoid processing nested blocks twice
        if element.find_parent(block_tags):
            continue

        if element.name in ["h1", "h2", "h3", "h4", "h5", "h6"]:

            title = normalize_text(
                element.get_text(" ", strip=True)
            )

            if title:
                level = int(element.name[1])
                output.append("\n" + "#" * level + " " + title)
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

    # 5. Assemble readable document
    clean_text = "\n\n".join(output)

    clean_text = re.sub(r"\n{3,}", "\n\n", clean_text)
    clean_text = clean_text.strip()

    if not clean_text:
        raise RuntimeError("Cleaned document is empty.")

    # 6. Save cleaned text
    OUTPUT_PATH.write_text(
        clean_text,
        encoding="utf-8"
    )

    # 7. Record cleaning statistics
    stats = {
        "doc_id": "DOC01",
        "title": "Hong Kong",
        "source": "Wikivoyage",
        "revision_id": 5431932,
        "cleaning_method": "BeautifulSoup HTML extraction",
        "original_html_bytes": len(html),
        "cleaned_characters": len(clean_text),
        "content_blocks": counts,
        "output_file": str(OUTPUT_PATH.relative_to(PROJECT_ROOT))
    }

    STATS_PATH.write_text(
        json.dumps(stats, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    # 8. Print results
    print("\nCleaning completed successfully.")

    print("\nContent statistics:")

    for key, value in counts.items():
        print(f"{key}: {value}")

    print("\nOriginal HTML bytes:", len(html))
    print("Cleaned characters:", len(clean_text))

    print("\nOutput files:")
    print(OUTPUT_PATH)
    print(STATS_PATH)

    print("\nFirst 1500 characters:")
    print(clean_text[:1500])


if __name__ == "__main__":
    clean_source()
