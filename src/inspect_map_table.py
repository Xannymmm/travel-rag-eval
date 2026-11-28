
from pathlib import Path
from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parent.parent

HTML_PATH = (
    PROJECT_ROOT / "data" / "raw"
    / "doc01_wikivoyage_hong_kong.html"
)

soup = BeautifulSoup(
    HTML_PATH.read_bytes(),
    "html.parser"
)

# Find the map-related text
target = soup.find(
    string=lambda t: t and
    "Routes through Hong Kong" in t
)

if target is None:
    print("Target text not found.")
    raise SystemExit

# Find the complete table
table = target.find_parent("table")

if table is None:
    print("Containing table not found.")
    raise SystemExit

print("=" * 60)
print("MAP TABLE INSPECTION")
print("=" * 60)

print("\n1. Table attributes:")
print("Class:", table.get("class"))
print("ID:", table.get("id"))
print("Style:", table.get("style"))

print("\n2. Table text:")
print(table.get_text("\n", strip=True)[:6000])

print("\n3. Table HTML preview:")
print(str(table)[:4000])

print("\n4. Table row count:")
print(len(table.find_all("tr")))

print("\n5. Table cell count:")
print(len(table.find_all(["td", "th"])))
