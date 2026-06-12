"""Scrape candidate golden berry images from web search engines."""
from __future__ import annotations

import argparse
from pathlib import Path

from icrawler.builtin import BingImageCrawler

# Mix synonyms + ripeness terms to maximize coverage.
QUERIES: dict[str, list[str]] = {
    "ripe": [
        "ripe golden berry physalis peruviana",
        "physalis peruviana orange fruit",
        "cape gooseberry ripe yellow",
        "uchuva madura fruit",
        "aguaymanto fruta madura",
    ],
    "unripe": [
        "unripe golden berry green",
        "physalis peruviana green unripe fruit",
        "cape gooseberry green husk",
        "uchuva verde",
        "aguaymanto verde",
    ],
}


def scrape_query(query: str, count: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    crawler = BingImageCrawler(
        feeder_threads=1,
        parser_threads=2,
        downloader_threads=4,
        storage={"root_dir": str(out_dir)},
    )
    crawler.crawl(keyword=query, max_num=count, min_size=(200, 200), file_idx_offset="auto")


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape candidate berry images")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--per-query", type=int, default=200)
    args = parser.parse_args()

    for hint, queries in QUERIES.items():
        for q in queries:
            slug = q.replace(" ", "_")
            target = args.out / hint / slug
            print(f"[scrape] {q} -> {target}")
            scrape_query(q, args.per_query, target)


if __name__ == "__main__":
    main()
