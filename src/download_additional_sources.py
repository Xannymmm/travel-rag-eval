
import requests
import hashlib
import json
import time

from pathlib import Path
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "https://en.wikivoyage.org/w/api.php"

HEADERS = {
    "User-Agent": "CS5481-Student-Project/1.0"
}

SOURCES = [
    {
        "doc_id": "DOC02",
        "title": "Kowloon",
        "page_title": "Hong Kong/Kowloon",
        "page_id": 14911,
        "revision_id": 5435962
    },
    {
        "doc_id": "DOC03",
        "title": "New Territories",
        "page_title": "Hong Kong/New Territories",
        "page_id": 14913,
        "revision_id": 5435967
    },
    {
        "doc_id": "DOC04",
        "title": "Lantau Island",
        "page_title": "Hong Kong/Lantau",
        "page_id": 14912,
        "revision_id": 5351791
    }
]


def download_source(source):

    doc_id = source["doc_id"]
    revision_id = source["revision_id"]

    url = (
        "https://en.wikivoyage.org/w/index.php"
        f"?oldid={revision_id}"
    )

    html_path = (
        RAW_DIR / f"{doc_id.lower()}_wikivoyage.html"
    )

    metadata_path = (
        RAW_DIR / f"{doc_id.lower()}_metadata.json"
    )

    print("\n" + "=" * 60)
    print("Downloading:", source["title"])
    print("Revision ID:", revision_id)

    response = requests.get(
        url,
        headers=HEADERS,
        timeout=60
    )

    response.raise_for_status()

    content_type = response.headers.get(
        "Content-Type", ""
    )

    if "text/html" not in content_type:
        raise RuntimeError(
            f"Unexpected content type: {content_type}"
        )

    html_bytes = response.content

    if len(html_bytes) < 10000:
        raise RuntimeError(
            f"Downloaded HTML is unexpectedly small: {len(html_bytes)}"
        )

    # Calculate SHA-256
    sha256 = hashlib.sha256(html_bytes).hexdigest()

    # Save original HTML
    html_path.write_bytes(html_bytes)

    # Save metadata
    metadata = {
        **source,
        "source": "Wikivoyage",
        "source_url": url,
        "revision_url": url,
        "license": "CC BY-SA 4.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "language": "English",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "raw_file": html_path.name,
        "raw_size_bytes": len(html_bytes),
        "raw_sha256": sha256
    }

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("HTML saved:", html_path.name)
    print("Metadata saved:", metadata_path.name)
    print("HTML size:", len(html_bytes), "bytes")
    print("SHA-256:", sha256)


def main():

    print("=" * 60)
    print("WIKIVOYAGE BATCH DATA COLLECTION")
    print("=" * 60)

    for source in SOURCES:

        try:
            download_source(source)

        except Exception as error:
            print("DOWNLOAD FAILED:", source["doc_id"])
            print("Error:", error)

        time.sleep(1)

    print("\nBatch download finished.")


if __name__ == "__main__":
    main()
