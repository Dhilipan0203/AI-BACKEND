"""
tools.py — production-safe web search + scraping utilities

Env-loading strategy
────────────────────
main.py calls load_dotenv() BEFORE importing this module, so env vars
are already set by the time this file is imported during a normal server
start.  The load_dotenv() call below is a safety net for two cases:
  • Running tools.py directly (python tools.py / pytest)
  • Any future code path that imports tools before main bootstraps

TavilyClient is initialised LAZILY via _get_tavily_client().
No validation or network call happens at import time.
"""

import os
import json
import time
import logging
from pathlib import Path
from functools import lru_cache

import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
from urllib.parse import urlparse
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from dotenv import load_dotenv


# -----------------------------------------------------------------
# ENV — safety-net load (no-op if main.py already called it first)
# override=False keeps real env vars from Render / shell intact.
# -----------------------------------------------------------------
_ENV_PATH = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=False)


# -----------------------------------------------------------------
# LOGGING
# -----------------------------------------------------------------
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# -----------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------
MAX_CONTENT_LENGTH  = 3000
REQUEST_TIMEOUT     = 8
MAX_RESULTS         = 5
MIN_PARAGRAPH_LENGTH = 40

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}


# -----------------------------------------------------------------
# LAZY TAVILY CLIENT
# Not instantiated at module level — safe to import without the key.
# _get_tavily_client() raises RuntimeError (not ValueError) so callers
# get a clear, actionable message that shows up in Render logs.
# -----------------------------------------------------------------
_tavily_client: TavilyClient | None = None


def _get_tavily_client() -> TavilyClient:
    global _tavily_client
    if _tavily_client is None:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise RuntimeError(
                "TAVILY_API_KEY is not set. "
                "Add it to backend/.env (local) or as an environment variable (Render)."
            )
        _tavily_client = TavilyClient(api_key=api_key)
        logger.warning("TavilyClient initialised OK")
    return _tavily_client


# -----------------------------------------------------------------
# HTTP SESSION + RETRY
# -----------------------------------------------------------------
session = requests.Session()

_retry = Retry(
    total=2,
    backoff_factor=0.5,
    status_forcelist=[429, 500, 502, 503, 504],
)
_adapter = HTTPAdapter(
    pool_connections=10,
    pool_maxsize=10,
    max_retries=_retry,
)
session.mount("http://",  _adapter)
session.mount("https://", _adapter)


# -----------------------------------------------------------------
# URL VALIDATION
# -----------------------------------------------------------------
def is_valid_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return False
        if parsed.hostname in ("localhost", "127.0.0.1", "0.0.0.0"):
            return False
        return True
    except Exception:
        return False


# -----------------------------------------------------------------
# WEB SEARCH
# -----------------------------------------------------------------
@lru_cache(maxsize=32)
def web_search(query: str, max_results: int = MAX_RESULTS) -> dict:
    logger.warning("Searching: %s", query)
    try:
        client   = _get_tavily_client()
        response = client.search(
            query=query,
            search_depth="advanced",
            max_results=max_results,
            include_raw_content=True,
        )

        results_list = []
        for result in response.get("results", []):
            link = result.get("url", "")
            if not link:
                continue
            results_list.append({
                "title":       result.get("title", ""),
                "link":        link,
                "snippet":     (result.get("content") or "")[:400],
                "raw_content": (result.get("raw_content") or "")[:3000],
            })

        logger.warning("Search completed: %d results", len(results_list))
        return {"status": "success", "query": query, "results": results_list}

    except Exception as exc:
        logger.error("Search failed: %s", exc)
        return {"status": "error", "message": str(exc), "results": []}


# -----------------------------------------------------------------
# HTML CLEANING
# -----------------------------------------------------------------
def clean_html(soup: BeautifulSoup) -> BeautifulSoup:
    for tag in soup(["script", "style", "nav", "footer", "header",
                     "aside", "form", "noscript", "svg", "iframe"]):
        tag.decompose()
    return soup


# -----------------------------------------------------------------
# CONTENT EXTRACTION
# -----------------------------------------------------------------
def extract_content(soup: BeautifulSoup) -> str:
    body = (
        soup.find("article")
        or soup.find("main")
        or soup.find("div", {"id": "content"})
        or soup.find("div", {"class": "content"})
        or soup.body
    )
    paragraphs = body.find_all("p") if body else soup.find_all("p")

    parts = []
    for p in paragraphs:
        text = p.get_text(separator=" ", strip=True)
        if len(text) >= MIN_PARAGRAPH_LENGTH:
            parts.append(text)

    return " ".join(parts)[:MAX_CONTENT_LENGTH]


# -----------------------------------------------------------------
# SCRAPE URL
# -----------------------------------------------------------------
@lru_cache(maxsize=64)
def scrape_url(url: str) -> dict:
    logger.warning("Scraping: %s", url)

    if not is_valid_url(url):
        return {"status": "error", "message": "Invalid URL", "url": url}

    try:
        response = session.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)

        if response.status_code != 200:
            return {"status": "error", "message": f"HTTP {response.status_code}", "url": url}

        if "text/html" not in response.headers.get("Content-Type", ""):
            return {"status": "error", "message": "Non-HTML content", "url": url}

        soup    = clean_html(BeautifulSoup(response.text, "html.parser"))
        content = extract_content(soup)

        if not content.strip():
            return {"status": "error", "message": "No readable content found", "url": url}

        logger.warning("Scraping successful: %s", url[:80])
        return {"status": "success", "url": url, "content": content}

    except requests.exceptions.Timeout:
        return {"status": "error", "message": "Request timed out", "url": url}
    except requests.exceptions.ConnectionError:
        return {"status": "error", "message": "Connection failed", "url": url}
    except Exception as exc:
        logger.error("Scraping failed: %s", exc)
        return {"status": "error", "message": str(exc), "url": url}


# -----------------------------------------------------------------
# SELF-TEST
# -----------------------------------------------------------------
if __name__ == "__main__":
    start = time.time()
    res   = web_search("Latest AI trends 2026")
    print(json.dumps(res, indent=2))
    if res.get("status") == "success" and res.get("results"):
        first = res["results"][0]["link"]
        print(json.dumps(scrape_url(first), indent=2))
    logger.warning("Done in %.2fs", time.time() - start)
