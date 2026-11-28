
from pathlib import Path
from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parent.parent

HTML_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "doc01_wikivoyage_hong_kong.html"
)


def inspect_source():
    html = HTML_PATH.read_bytes()
    soup = BeautifulSoup(html, "html.parser")

    print("=" * 60)
    print("DOC01 HTML STRUCTURE INSPECTION")
    print("=" * 60)

    print("\n1. Page title:")
    print(soup.title.get_text(strip=True) if soup.title else "Not found")

    print("\n2. Main content container:")
    content = soup.select_one("#mw-content-text .mw-parser-output")

    if content is None:
        content = soup.select_one(".mw-parser-output")

    if content is None:
        print("Main content container not found!")
        return

    print("Found:", content.name, content.get("class"))

    print("\n3. Content statistics:")
    print("Paragraphs:", len(content.find_all("p")))
    print("Headings:", len(content.find_all(["h2", "h3", "h4"])))
    print("Lists:", len(content.find_all(["ul", "ol"])))
    print("Tables:", len(content.find_all("table")))

    print("\n4. Article headings:")

    for heading in content.find_all(["h2", "h3", "h4"]):
        title = heading.get_text(" ", strip=True)
        if title:
            print("-", title)

    print("\n5. First 2500 characters of article text:")

    text = content.get_text("\n", strip=True)
    print(text[:2500])

    print("\n6. Total extracted text characters:")
    print(len(text))


if __name__ == "__main__":
    inspect_source()
