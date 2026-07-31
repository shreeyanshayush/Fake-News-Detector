"""
Pull live articles from NewsAPI.org and store them (unlabeled) in SQLite,
ready to be classified by predict.py.

Requires a free API key from https://newsapi.org/ set as an environment
variable NEWS_API_KEY, or passed via --api-key.

Usage:
    export NEWS_API_KEY=your_key_here
    python fetch_news.py --query "election" --page-size 50
    python fetch_news.py --top-headlines --country us
"""
import argparse
import os

import requests
from dotenv import load_dotenv

load_dotenv()  # picks up NEWS_API_KEY from a .env file in the project root, if present

from db.db_utils import get_connection, init_db, insert_article

BASE_URL = "https://newsapi.org/v2"


def fetch_everything(api_key, query, page_size, language="en"):
    resp = requests.get(
        f"{BASE_URL}/everything",
        params={
            "q": query,
            "pageSize": page_size,
            "language": language,
            "sortBy": "publishedAt",
            "apiKey": api_key,
        },
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json().get("articles", [])


def fetch_top_headlines(api_key, country, page_size):
    resp = requests.get(
        f"{BASE_URL}/top-headlines",
        params={"country": country, "pageSize": page_size, "apiKey": api_key},
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json().get("articles", [])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-key", default=os.environ.get("NEWS_API_KEY"))
    parser.add_argument("--query", default=None, help="Search term for /everything endpoint")
    parser.add_argument("--top-headlines", action="store_true", help="Use /top-headlines instead of /everything")
    parser.add_argument("--country", default="us")
    parser.add_argument("--page-size", type=int, default=50)
    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit("Missing News API key. Set NEWS_API_KEY or pass --api-key.")

    if args.top_headlines:
        articles = fetch_top_headlines(args.api_key, args.country, args.page_size)
    else:
        if not args.query:
            raise SystemExit("--query is required unless using --top-headlines")
        articles = fetch_everything(args.api_key, args.query, args.page_size)

    init_db()
    conn = get_connection()

    inserted = 0
    for a in articles:
        # Combine title + description + content for a richer text field,
        # since NewsAPI truncates 'content' for free-tier accounts.
        text = " ".join(filter(None, [a.get("title"), a.get("description"), a.get("content")]))
        if not text.strip():
            continue
        rid = insert_article(
            conn,
            title=a.get("title"),
            text=text,
            source=(a.get("source") or {}).get("name"),
            url=a.get("url"),
            published_at=a.get("publishedAt"),
            label=None,  # unlabeled: to be classified by predict.py
        )
        if rid:
            inserted += 1

    conn.close()
    print(f"Fetched {len(articles)} articles, inserted {inserted} new unlabeled articles.")


if __name__ == "__main__":
    main()
