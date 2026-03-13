"""
data_ingestion.py
-----------------
News ingestion pipeline supporting:
  - NewsAPI (requires free API key from newsapi.org)
  - GDELT Project (completely free, no key needed)
  - Local mock CSV fallback (for testing without internet)
"""

import requests
import pandas as pd
import sqlite3
import logging
from datetime import datetime, timedelta
from pathlib import Path
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# --- Keywords used to filter relevant risk-related news ---
RISK_KEYWORDS = [
    "sanctions", "war", "conflict", "blockade", "military",
    "strike", "protest", "earthquake", "flood", "typhoon",
    "bankruptcy", "cyberattack", "explosion", "port closure",
    "Iran", "Strait of Hormuz", "Red Sea", "South China Sea",
    "Taiwan Strait", "Bosphorus", "Suez Canal"
]

GEO_KEYWORDS = [
    "Taiwan", "Saudi Arabia", "Bangladesh", "Netherlands",
    "China", "India", "Turkey", "Nigeria", "Iran",
    "Persian Gulf", "Hormuz", "Shanghai", "Rotterdam",
    "Istanbul", "Lagos", "Mumbai", "Dhaka", "Hsinchu"
]


class NewsIngester:
    def __init__(self, db_path: str = "data/news.db", news_api_key: str = None):
        self.db_path = db_path
        self.news_api_key = news_api_key
        self._init_db()

    def _init_db(self):
        """Initialize SQLite database to store fetched news."""
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS news (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                news_id     TEXT UNIQUE,
                title       TEXT,
                content     TEXT,
                source      TEXT,
                published_at TEXT,
                fetched_at  TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        conn.close()
        logger.info(f"Database ready at: {self.db_path}")

    def save_articles(self, articles: list[dict]) -> int:
        """Save list of article dicts to SQLite. Returns count of new rows inserted."""
        conn = sqlite3.connect(self.db_path)
        inserted = 0
        for art in articles:
            try:
                conn.execute(
                    "INSERT OR IGNORE INTO news (news_id, title, content, source, published_at) VALUES (?,?,?,?,?)",
                    (art.get("id"), art.get("title"), art.get("content"),
                     art.get("source"), art.get("published_at"))
                )
                if conn.total_changes > inserted:
                    inserted += 1
            except Exception as e:
                logger.warning(f"Failed to insert article: {e}")
        conn.commit()
        conn.close()
        logger.info(f"Saved {inserted} new articles to DB.")
        return inserted

    # ------------------------------------------------------------------ #
    #  SOURCE 1: NewsAPI (free tier: 100 req/day)                         #
    #  Get key at: https://newsapi.org/register                           #
    # ------------------------------------------------------------------ #
    def fetch_newsapi(self, days_back: int = 3) -> list[dict]:
        """Fetch articles from NewsAPI matching risk keywords."""
        if not self.news_api_key:
            logger.warning("NewsAPI key not provided. Skipping NewsAPI fetch.")
            return []

        query = " OR ".join(RISK_KEYWORDS[:8])  # API limits query length
        from_date = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")
        url = (
            f"https://newsapi.org/v2/everything"
            f"?q={query}&from={from_date}&sortBy=publishedAt"
            f"&language=en&pageSize=50&apiKey={self.news_api_key}"
        )
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()
            articles = []
            for i, art in enumerate(data.get("articles", [])):
                articles.append({
                    "id": f"NAPI_{from_date}_{i:04d}",
                    "title": art.get("title", ""),
                    "content": (art.get("description") or "") + " " + (art.get("content") or ""),
                    "source": art.get("source", {}).get("name", "NewsAPI"),
                    "published_at": art.get("publishedAt", "")
                })
            logger.info(f"NewsAPI: Fetched {len(articles)} articles.")
            return articles
        except Exception as e:
            logger.error(f"NewsAPI fetch failed: {e}")
            return []

    # ------------------------------------------------------------------ #
    #  SOURCE 2: GDELT Project (100% free, no key, real-time geopolitics) #
    #  Docs: https://www.gdeltproject.org/data.html                       #
    # ------------------------------------------------------------------ #
    def fetch_gdelt(self, max_records: int = 100) -> list[dict]:
        """
        Fetch from GDELT DOC 2.0 API — filters by geo-political keywords.
        GDELT is updated every 15 minutes and covers global news.
        """
        query = " OR ".join(f'"{kw}"' for kw in GEO_KEYWORDS[:5])
        url = (
            f"https://api.gdeltproject.org/api/v2/doc/doc"
            f"?query={requests.utils.quote(query)}"
            f"&mode=artlist&maxrecords={max_records}"
            f"&format=json&sort=datedesc"
        )
        try:
            response = requests.get(url, timeout=15)
            response.raise_for_status()
            data = response.json()
            articles = []
            for i, art in enumerate(data.get("articles", [])):
                articles.append({
                    "id": f"GDELT_{art.get('seendate', 'NA')}_{i:04d}",
                    "title": art.get("title", ""),
                    "content": art.get("title", "") + " " + art.get("url", ""),
                    "source": art.get("domain", "GDELT"),
                    "published_at": art.get("seendate", "")
                })
            logger.info(f"GDELT: Fetched {len(articles)} articles.")
            return articles
        except Exception as e:
            logger.error(f"GDELT fetch failed: {e}")
            return []

    # ------------------------------------------------------------------ #
    #  SOURCE 3: Mock CSV (for offline/testing use)                       #
    # ------------------------------------------------------------------ #
    def fetch_mock(self, mock_path: str = "data/mock_news.csv") -> list[dict]:
        """Load from local mock CSV — safe fallback for demos and CI."""
        try:
            df = pd.read_csv(mock_path)
            articles = df.rename(columns={
                "news_id": "id",
                "published_at": "published_at"
            }).to_dict(orient="records")
            logger.info(f"Mock: Loaded {len(articles)} articles from {mock_path}.")
            return articles
        except Exception as e:
            logger.error(f"Mock CSV load failed: {e}")
            return []

    def run(self, use_mock: bool = False, days_back: int = 3) -> pd.DataFrame:
        """
        Main ingestion entrypoint.
        Set use_mock=True to run offline with sample data.
        """
        if use_mock:
            logger.info("Running in MOCK mode (offline).")
            articles = self.fetch_mock()
        else:
            logger.info("Running in LIVE mode.")
            articles = self.fetch_newsapi(days_back) + self.fetch_gdelt()

        if articles:
            self.save_articles(articles)

        # Return as DataFrame for downstream pipeline
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query("SELECT * FROM news ORDER BY published_at DESC", conn)
        conn.close()
        return df


if __name__ == "__main__":
    ingester = NewsIngester(
        db_path="data/news.db",
        news_api_key=None  # Replace with your key from newsapi.org (free)
    )
    # Use mock=True for offline demo. Set to False + add API key for live data.
    df = ingester.run(use_mock=True)
    print(f"\n✅ Total articles in DB: {len(df)}")
    print(df[["title", "source", "published_at"]].to_string(index=False))
