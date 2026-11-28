#
# import requests
# import time
#
# API_URL = "https://en.wikivoyage.org/w/api.php"
#
# TITLES = [
#     "Hong Kong Island",
#     "Kowloon",
#     "New Territories",
#     "Lantau Island"
# ]
#
# HEADERS = {
#     "User-Agent": "CS5481-Student-Project/1.0"
# }
#
#
# def query_revision(title):
#
#     params = {
#         "action": "query",
#         "titles": title,
#         "prop": "revisions",
#         "rvprop": "ids|timestamp|size",
#         "rvlimit": 1,
#         "format": "json",
#         "formatversion": 2
#     }
#
#     response = requests.get(
#         API_URL,
#         params=params,
#         headers=HEADERS,
#         timeout=30
#     )
#
#     response.raise_for_status()
#
#     data = response.json()
#
#     if "error" in data:
#         print("API Error:", data["error"])
#         return
#
#     page = data["query"]["pages"][0]
#
#     if "missing" in page:
#         print("Page not found:", title)
#         return
#
#     revisions = page.get("revisions", [])
#
#     if not revisions:
#         print("No revision found:", title)
#         return
#
#     revision = revisions[0]
#
#     print("\nTitle:", page["title"])
#     print("Page ID:", page["pageid"])
#     print("Revision ID:", revision["revid"])
#     print("Size:", revision["size"], "bytes")
#     print("Updated:", revision["timestamp"])
#
#
# if __name__ == "__main__":
#
#     print("=" * 60)
#     print("WIKIVOYAGE REVISION INFORMATION")
#     print("=" * 60)
#
#     for title in TITLES:
#         query_revision(title)
#         time.sleep(1)

import requests
import time

API_URL = "https://en.wikivoyage.org/w/api.php"

# TITLES = [
#     "Hong Kong Island",
#     "Kowloon",
#     "New Territories",
#     "Lantau Island"
# ]
TITLES = [
    "Hong Kong/Kowloon",
    "Hong Kong/New Territories",
    "Hong Kong/Lantau"
]
HEADERS = {
    "User-Agent": "CS5481-Student-Project/1.0"
}


def inspect_page(title):

    params = {
        "action": "query",
        "titles": title,
        "prop": "info|revisions",
        "rvprop": "ids|timestamp|size|content",
        "rvslots": "main",
        "rvlimit": 1,
        "format": "json",
        "formatversion": 2
    }

    response = requests.get(
        API_URL,
        params=params,
        headers=HEADERS,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    if "error" in data:
        print("API ERROR:", data["error"])
        return

    page = data["query"]["pages"][0]

    print("\n" + "=" * 60)
    print("TITLE:", page["title"])
    print("PAGE ID:", page["pageid"])
    print("IS REDIRECT:", page.get("redirect", False))

    revisions = page.get("revisions", [])

    if not revisions:
        print("No revision found.")
        return

    revision = revisions[0]

    print("REVISION ID:", revision["revid"])
    print("SIZE:", revision["size"])

    content = (
        revision.get("slots", {})
        .get("main", {})
        .get("content", "")
    )

    print("CONTENT PREVIEW:")
    print(content[:1000])


if __name__ == "__main__":

    for title in TITLES:
        inspect_page(title)
        time.sleep(1)
