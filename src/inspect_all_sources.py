
from pathlib import Path
from bs4 import BeautifulSoup
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

SOURCES = [
    {
        "doc_id": "DOC01",
        "file": "doc01_wikivoyage_hong_kong.html"
    },
    {
        "doc_id": "DOC02",
        "file": "doc02_wikivoyage.html"
    },
    {
        "doc_id": "DOC03",
        "file": "doc03_wikivoyage.html"
    },
    {
        "doc_id": "DOC04",
        "file": "doc04_wikivoyage.html"
    }
]


def inspect_source(source):

    path = RAW_DIR / source["file"]

    soup = BeautifulSoup(
        path.read_bytes(),
        "html.parser"
    )

    content = soup.select_one(
        "#mw-content-text .mw-parser-output"
    )

    if content is None:
        content = soup.select_one(".mw-parser-output")

    if content is None:
        print("ERROR: Main content not found:", source["doc_id"])
        return

    print("\n" + "=" * 65)
    print(source["doc_id"], "-", source["file"])
    print("=" * 65)

    print("HTML size:", path.stat().st_size)

    print("Paragraphs:", len(content.find_all("p")))
    print("Headings:", len(content.find_all(["h2", "h3", "h4"])))
    print("Lists:", len(content.find_all(["ul", "ol"])))
    print("Tables:", len(content.find_all("table")))

    print("\nArticle headings:")

    for heading in content.find_all(["h2", "h3", "h4"]):
        title = heading.get_text(" ", strip=True)

        if title:
            print("-", title)

    print("\nFirst 1000 characters:")

    print(
        content.get_text(" ", strip=True)[:1000]
    )

    print("\nLast 500 characters:")

    print(
        content.get_text(" ", strip=True)[-500:]
    )


if __name__ == "__main__":

    for source in SOURCES:
        inspect_source(source)
