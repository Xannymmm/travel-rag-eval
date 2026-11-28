"""Create a small SYNTHETIC chunk set so M2 can be developed before M1 delivers.

!! THIS IS NOT THE PROJECT CORPUS !!
The text below is hand-written placeholder prose about Hong Kong tourism.  It
exists only to exercise the pipeline (build -> verify -> search) and to give the
unit tests a deterministic input.  It is written to ``data/chunks_demo/`` and the
``--demo`` flag points the vector store at ``artifacts/vector_db_demo/`` so it can
never overwrite the real index.  Never submit a demo index or demo answers.

Usage::

    python -m src.make_demo_chunks
    python -m src.make_demo_chunks --out data/chunks_demo
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

DEMO_DOCS: List[Dict[str, str]] = [
    {
        "doc_id": "DEMO-HK-01",
        "title": "Victoria Peak and the Peak Tram",
        "source": "DEMO synthetic text (not the project corpus)",
        "text": (
            "Victoria Peak is the highest hill on Hong Kong Island and the most visited "
            "viewpoint in the city. The Peak Tram, a funicular railway that has been running "
            "since 1888, climbs from Garden Road in Central to the Peak Tower in roughly "
            "eight minutes. The lower terminus is a short walk from Central MTR station and "
            "from the Star Ferry pier. Tickets can be bought at the terminus, but the queue "
            "is longest in the late afternoon, so many visitors arrive before ten in the "
            "morning or buy a combined tram and Sky Terrace ticket online.\n\n"
            "The Sky Terrace 428 viewing platform sits on top of the Peak Tower and gives a "
            "360-degree view over the harbour, Kowloon and the outlying islands. On clear "
            "days the view extends to the New Territories. Visibility is the main risk: in "
            "spring the harbour is often covered by mist and low cloud, and the platform can "
            "be inside the cloud even when Central is sunny. Checking the official weather "
            "observatory report before buying a ticket is worthwhile.\n\n"
            "Walking is free and often better than the paid platforms. The Peak Circle Walk "
            "is a flat, paved loop of about three and a half kilometres that circles the peak "
            "at roughly four hundred metres above sea level. Lugard Road, the western half of "
            "the loop, has the classic view down over the harbour. The walk takes about an "
            "hour at a slow pace, has public toilets and drinking fountains at both ends, and "
            "is suitable for strollers but not for wheelchairs because of a few short slopes. "
            "Buses 15 and 15B run from Central to the Peak and are cheaper than the tram; the "
            "number 15 route is scenic but winding, so passengers who get car sick should "
            "prefer the tram. Taxis from Central cost more and are metered.\n\n"
            "Facilities at the top include restaurants, a shopping arcade, public toilets and "
            "a post office. The Peak is busiest on weekends and on public holidays, when the "
            "tram can wait for more than an hour. Visitors who only want the view can take "
            "bus 15 up and the tram down, which usually halves the total waiting time."
        ),
    },
    {
        "doc_id": "DEMO-HK-02",
        "title": "Star Ferry and the Victoria Harbour waterfront",
        "source": "DEMO synthetic text (not the project corpus)",
        "text": (
            "The Star Ferry crosses Victoria Harbour between Tsim Sha Tsui in Kowloon and "
            "Central on Hong Kong Island. The crossing takes about ten minutes and costs only "
            "a few Hong Kong dollars. Two classes are sold: the upper deck costs slightly more "
            "and is usually less crowded. The ferry has operated since the nineteenth century "
            "and the green and white boats are a recognised symbol of the city. Payment is by "
            "Octopus card or by coins at the turnstile; notes are not accepted, and there is "
            "no change machine on the Kowloon side.\n\n"
            "The Tsim Sha Tsui promenade, also called the Avenue of Stars, runs along the "
            "waterfront east of the Star Ferry pier. It is free, open at all hours and paved, "
            "which makes it the easiest place to see the skyline without paying for a "
            "viewing deck. The Symphony of Lights show starts at eight in the evening and "
            "lasts about ten minutes; the best free views are from the promenade and from the "
            "Central ferry piers. On the Hong Kong Island side, the Central to Admiralty "
            "waterfront has a smaller promenade and several open-air restaurants.\n\n"
            "Harbour cruises range from a short forty-five minute loop to dinner cruises of "
            "two hours or more. The cheaper sightseeing boats leave from Tsim Sha Tsui and "
            "from Central pier 9. Tickets sold on the pavement by people with clipboards are "
            "usually for the same boats at a higher price; buying at the official kiosk is "
            "safer. Ferries to outlying islands such as Cheung Chau, Lamma and Peng Chau leave "
            "from Central piers 4 to 6 and are a cheap way to spend half a day. Schedules are "
            "posted at each pier and are also published by the transport operator.\n\n"
            "Weather matters more than in most cities: the harbour is exposed, and typhoon "
            "signal number eight stops most ferry services. When a typhoon signal is hoisted, "
            "services are suspended and the piers close, so visitors should keep an eye on the "
            "official announcements rather than waiting at the pier."
        ),
    },
    {
        "doc_id": "DEMO-HK-03",
        "title": "Getting around: MTR, Octopus card and airport transfer",
        "source": "DEMO synthetic text (not the project corpus)",
        "text": (
            "The Mass Transit Railway, usually called the MTR, is the backbone of public "
            "transport in Hong Kong. It opened in 1979 and now includes ten urban lines plus "
            "the Airport Express and several light rail routes in the New Territories. Trains "
            "run from about six in the morning until after midnight, and signs, announcements "
            "and ticket machines are in Chinese and English. Fares depend on the distance "
            "travelled and are cheaper with an Octopus card than with a single-journey ticket.\n\n"
            "The Octopus card is a stored-value smart card introduced in 1997. It is used on "
            "the MTR, buses, the Star Ferry, the Peak Tram, in convenience stores, supermarkets "
            "and many cafes. A refundable deposit is charged on the standard adult card, and "
            "the balance and deposit can be refunded at customer service centres. Children, "
            "students and senior citizens are entitled to concessionary fares, but the "
            "concession cards require proof of age or student status. Tourists staying only a "
            "few days often buy a single-journey ticket or use a contactless bank card, "
            "although not every bus accepts contactless payment.\n\n"
            "The Airport Express connects Hong Kong International Airport with Tsing Yi, "
            "Kowloon and Central. The trip to Central takes about twenty-four minutes and "
            "runs every ten to twelve minutes for most of the day. In-town check-in is "
            "available at Kowloon and Hong Kong stations for passengers on participating "
            "airlines, which lets travellers drop bags hours before departure. Airport buses "
            "are slower but cheaper and serve hotels that the train does not reach; the A11 "
            "and A21 routes are the most useful for visitors staying on Hong Kong Island and "
            "in Tsim Sha Tsui respectively.\n\n"
            "Taxis are metered and plentiful, but drivers may refuse a trip that crosses the "
            "harbour during shift changes. Ride-hailing apps work in the city, and fares are "
            "usually close to the meter. Trams on Hong Kong Island, known locally as ding "
            "dongs, cost a flat fare and are slow but good for short hops along the northern "
            "coast. Buses are the only public transport to many beaches and hiking trailheads."
        ),
    },
    {
        "doc_id": "DEMO-HK-04",
        "title": "Food, markets and street eating",
        "source": "DEMO synthetic text (not the project corpus)",
        "text": (
            "Hong Kong food culture mixes Cantonese cooking with influences from elsewhere in "
            "southern China and from Southeast Asia. Dim sum is the best-known meal: small "
            "steamed and fried dishes served with tea, usually eaten in the morning and early "
            "afternoon. Restaurants range from large banquet halls to small neighbourhood "
            "shops, and many serve dim sum only until mid-afternoon. Prices are shown on a "
            "trolley card or an order sheet, and the final bill usually includes a tea charge "
            "and a ten per cent service charge.\n\n"
            "Street food is concentrated in a few areas. Temple Street in Yau Ma Tei has a "
            "night market with clothes, electronics and souvenirs as well as food stalls; it "
            "is busiest after eight in the evening. Mong Kok has the Ladies Market and the "
            "Flower Market, and Sham Shui Po has cheap electronics and a well-known cluster of "
            "noodle shops. Dai pai dong, the open-air cooked food stalls, are now rare but a "
            "few survive in Central and in the New Territories. Hygiene standards vary, and "
            "visitors with sensitive stomachs should prefer stalls with high turnover.\n\n"
            "Vegetarian and halal food is available but less common outside the main tourist "
            "districts. Many Cantonese dishes use oyster sauce, dried shrimp or pork, so "
            "vegetarians should ask explicitly rather than relying on menu labels. Several "
            "restaurants near Kowloon Mosque serve halal Cantonese food, and the larger hotels "
            "can arrange special meals with notice.\n\n"
            "Tap water is treated and considered safe to drink, although many residents boil "
            "it or buy bottled water. Tipping is not expected in restaurants because a service "
            "charge is normally added, but small change is appreciated by taxi drivers and "
            "hotel staff. Reservations are essential for popular dim sum restaurants on "
            "weekends, and many smaller shops close on one weekday, so checking opening hours "
            "before travelling across the city saves time."
        ),
    },
    {
        "doc_id": "DEMO-HK-05",
        "title": "Museums, parks and practical visitor information",
        "source": "DEMO synthetic text (not the project corpus)",
        "text": (
            "The Leisure and Cultural Services Department operates most of the public museums "
            "in Hong Kong, including the Hong Kong Museum of History, the Hong Kong Museum of "
            "Art, the Hong Kong Science Museum and the Hong Kong Space Museum. Several of "
            "these museums waive admission on designated days, and some are free every day. "
            "Opening hours change on public holidays and on the day before a holiday, so the "
            "official museum website should be checked before a visit. Special exhibitions "
            "usually charge a separate ticket even when general admission is free.\n\n"
            "Public parks are free and generally well maintained. Hong Kong Park in Admiralty "
            "contains an aviary and a conservatory and is close to the Peak Tram lower "
            "terminus. Kowloon Park in Tsim Sha Tsui has a swimming pool, a sculpture walk and "
            "a flamingo pond. Victoria Park in Causeway Bay is the largest park on Hong Kong "
            "Island and hosts festivals and markets. Most parks open early and close late, and "
            "drinking water and toilets are available.\n\n"
            "Hiking is one of the least expensive activities in the city. The MacLehose Trail "
            "crosses the New Territories from east to west in ten sections, and the Dragon's "
            "Back ridge on Hong Kong Island is a short and popular walk with bus access at "
            "both ends. Trails are marked but mobile coverage is patchy, and the summer heat "
            "and humidity are dangerous for unprepared walkers. Carrying at least two litres "
            "of water per person and starting before nine in the morning are basic precautions.\n\n"
            "The Hong Kong Tourism Board publishes free maps, a visitor hotline and a website "
            "with event listings. Tourist information centres are located at the airport, in "
            "Tsim Sha Tsui and at the Peak. The official weather observatory issues typhoon "
            "and rainstorm warnings; when a black rainstorm warning or typhoon signal eight is "
            "in force, schools close, ferries stop and many businesses shut, so plans should "
            "stay flexible. Emergency calls to 999 are free from any phone."
        ),
    },
]


def chunk_text(text: str, size: int, overlap: int) -> List[Tuple[int, int, str]]:
    """Character windows that prefer to end on a sentence boundary."""
    cleaned = re.sub(r"[ \t]+", " ", text)
    cleaned = re.sub(r"\n{2,}", "\n", cleaned).strip()
    pieces: List[Tuple[int, int, str]] = []
    start, length = 0, len(cleaned)
    while start < length:
        end = min(start + size, length)
        if end < length:
            window = cleaned[start:end]
            cut = max(window.rfind("."), window.rfind("。"), window.rfind("!"),
                      window.rfind("?"), window.rfind("\n"))
            if cut > int(size * 0.6):
                end = start + cut + 1
        piece = cleaned[start:end].strip()
        if len(piece) >= 20:
            pieces.append((start, end, piece))
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return pieces


def write_demo(out_dir: Path, sizes: Dict[str, Tuple[int, int]]) -> Dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}

    with (out_dir / "demo_docs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["doc_id", "title", "source", "n_chars"])
        for doc in DEMO_DOCS:
            writer.writerow([doc["doc_id"], doc["title"], doc["source"], len(doc["text"])])

    for strategy, (size, overlap) in sizes.items():
        rows = []
        for doc in DEMO_DOCS:
            for index, (start, end, piece) in enumerate(chunk_text(doc["text"], size, overlap)):
                rows.append({
                    "chunk_id": "{}-{}-{:03d}".format(doc["doc_id"], strategy, index),
                    "doc_id": doc["doc_id"],
                    "text": piece,
                    "source": doc["source"],
                    "location": "chars {}-{}".format(start, end),
                    "strategy_id": strategy,
                    "title": doc["title"],
                    "chunk_size": size,
                    "overlap": overlap,
                })
        path = out_dir / "{}.jsonl".format(strategy)
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[strategy] = len(rows)
        print("wrote {:>4} chunks -> {} (size={}, overlap={})".format(
            len(rows), path, size, overlap))

    (out_dir / "README_DEMO.txt").write_text(
        "SYNTHETIC DEMO CHUNKS - NOT THE PROJECT CORPUS.\n"
        "Generated by src/make_demo_chunks.py for pipeline tests only.\n"
        "Never submit answers or indexes built from this folder.\n",
        encoding="utf-8",
    )
    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/chunks_demo")
    parser.add_argument("--a-size", type=int, default=800)
    parser.add_argument("--a-overlap", type=int, default=100)
    parser.add_argument("--b-size", type=int, default=1600)
    parser.add_argument("--b-overlap", type=int, default=100)
    args = parser.parse_args(argv)
    write_demo(Path(args.out), {
        "A": (args.a_size, args.a_overlap),
        "B": (args.b_size, args.b_overlap),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
