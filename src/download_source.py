
import requests
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Output directory
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Source information
DOC_ID = "DOC01"
TITLE = "Hong Kong"
REVISION_ID = 5431932

SOURCE_URL = (
    "https://en.wikivoyage.org/w/index.php"
    "?oldid=5431932"
)

REVISION_URL = SOURCE_URL

HTML_PATH = RAW_DIR / "doc01_wikivoyage_hong_kong.html"
META_PATH = RAW_DIR / "doc01_metadata.json"


def download_source():
    headers = {
        "User-Agent": "CS5481-Student-Project/1.0"
    }

    print("Downloading:", SOURCE_URL)

    response = requests.get(
        SOURCE_URL,
        headers=headers,
        timeout=60
    )

    response.raise_for_status()

    # Save original HTML without modifying its contents
    html_bytes = response.content
    HTML_PATH.write_bytes(html_bytes)

    # Calculate SHA-256
    sha256 = hashlib.sha256(html_bytes).hexdigest()

    metadata = {
        "doc_id": DOC_ID,
        "title": TITLE,
        "source": "Wikivoyage",
        "source_url": SOURCE_URL,
        "revision_url": REVISION_URL,
        "revision_id": REVISION_ID,
        "language": "English",
        "license": "CC BY-SA 4.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "raw_file": HTML_PATH.name,
        "raw_size_bytes": len(html_bytes),
        "raw_sha256": sha256
    }

    META_PATH.write_text(
        json.dumps(metadata, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\nDownload completed successfully.")
    print("HTML file:", HTML_PATH)
    print("Metadata:", META_PATH)
    print("Size:", len(html_bytes), "bytes")
    print("SHA-256:", sha256)


if __name__ == "__main__":
    download_source()
