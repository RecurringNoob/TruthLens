"""Scrape articles from RSS feeds into scraped_articles.csv.

Improvements over the first version: browser-like User-Agent, retries, a delay
between requests, URL/title de-duplication, skipping Google News redirect links
(which cannot be fetched directly) and dropping articles with too little text.
"""
import time

import feedparser
import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Feeds that were dead or returned errors were removed (e.g. reutersagency.com).
RAW_RSS_FEEDS = [
    "http://feeds.bbci.co.uk/news/world/rss.xml",
    "http://feeds.bbci.co.uk/news/technology/rss.xml",
    "http://feeds.bbci.co.uk/news/business/rss.xml",
    "http://rss.cnn.com/rss/edition_world.rss",
    "http://rss.cnn.com/rss/edition_technology.rss",
    "https://feeds.npr.org/1004/rss.xml",
    "https://feeds.npr.org/1019/rss.xml",
    "https://www.theguardian.com/world/rss",
    "https://www.theguardian.com/technology/rss",
]

MAX_ARTICLES = 30000
MIN_CONTENT_CHARS = 200
DELAY_SECONDS = 0.5
OUT_FILE = "scraped_articles.csv"

session = requests.Session()
session.headers["User-Agent"] = "Mozilla/5.0 (compatible; FakeNewsResearchBot/1.0)"
session.mount("http://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
                                                       status_forcelist=[429, 500, 502, 503])))
session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
                                                        status_forcelist=[429, 500, 502, 503])))


def fetch_feed(url):
    try:
        return feedparser.parse(url)
    except Exception as e:
        print(f"Error fetching {url}: {e}")
        return None


def fetch_full_text(url):
    try:
        response = session.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")
        article = soup.find("article")
        paragraphs = (article or soup).find_all("p")
        good = [p.get_text(" ", strip=True) for p in paragraphs if len(p.get_text()) > 40]
        return " ".join(good)[:5000]
    except Exception as e:
        print(f"Error fetching article text from {url}: {e}")
        return ""


def main():
    articles, seen_urls, seen_titles = [], set(), set()

    for feed_url in RAW_RSS_FEEDS:
        feed = fetch_feed(feed_url)
        if not feed or not hasattr(feed, "entries"):
            continue
        for entry in feed.entries:
            title = entry.get("title", "").strip()
            link = entry.get("link", "").strip()
            if not title or not link:
                continue
            if "news.google.com" in link:  # redirect page, no article text
                continue
            if link in seen_urls or title.lower() in seen_titles:
                continue
            seen_urls.add(link)
            seen_titles.add(title.lower())

            content = fetch_full_text(link)
            time.sleep(DELAY_SECONDS)
            if len(content) < MIN_CONTENT_CHARS:
                continue  # paywalled / empty page

            articles.append({
                "title": title,
                "url": link,
                "published": entry.get("published", "").strip(),
                "feed": feed_url,
                "content": content,
            })
            if len(articles) >= MAX_ARTICLES:
                break
        if len(articles) >= MAX_ARTICLES:
            break

    print(f"\nSaving {len(articles)} articles to {OUT_FILE}...")
    pd.DataFrame(articles).to_csv(OUT_FILE, index=False, encoding="utf-8")
    print("Scraping completed!")


if __name__ == "__main__":
    main()
