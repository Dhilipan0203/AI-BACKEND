"""
pipeline.py — main research pipeline orchestrator (Google Gemini backend)

All Groq/llama references removed.  Critic LLM replaced with
ChatGoogleGenerativeAI (gemini-2.5-pro, temperature=0.2).

Architecture unchanged:
  Stage 1 — Search  (Tavily)
  Stage 2 — Scrape  (parallel HTTP / Tavily raw_content)
  Stage 3 — Reader  (Gemini via agents.process_content)
  Stage 4 — Writer  (Gemini via agents.generate_report)
  Stage 5 — Critic  (Gemini)

run_research_pipeline() always returns a dict, never raises.
Optional step_callback / log_callback hooks preserved for live UI updates.
"""

from agents import search_agent, process_content, generate_report
from tools   import scrape_url
from dotenv  import load_dotenv

from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeoutError
from langchain_google_genai  import ChatGoogleGenerativeAI
from langchain_core.prompts  import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field
from typing   import List, Optional, Callable

import json
import logging
import os
import re
import time
import traceback


# ─── ENV + LOGGING ────────────────────────────────────────────────────────────

load_dotenv()

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ─── CONFIG ───────────────────────────────────────────────────────────────────

# gemini-2.0-flash: stable, production-ready, supports temperature=0.2.
# gemini-2.5-pro has mandatory thinking that conflicts with temperature != 1.
GEMINI_MODEL = "gemini-2.0-flash"
TEMPERATURE  = 0.2

MAX_SOURCES        = 5
MAX_CONTENT_LENGTH = 10000
MIN_WORDS          = 30
MAX_URLS_TO_SCRAPE = 5

# ─── CONTENT CLEANER ─────────────────────────────────────────────────────────

# Patterns to strip from scraped web content before passing to LLMs
_NOISE_RE = re.compile(
    r'!\[[^\]]{0,200}\]\([^)]{0,500}\)'  # markdown images  ![alt](url)
    r'|!\[[^\]]{0,200}\]\[[^\]]{0,200}\]'  # markdown img refs ![alt][ref]
    r'|<[a-zA-Z/][^>]{0,300}>'             # HTML tags
    r'|(?:https?://\S+\.(?:png|jpg|jpeg|gif|webp|svg|ico)(?:\?\S*)?)',  # bare image URLs
    re.IGNORECASE,
)

_MULTI_BLANK_RE = re.compile(r'\n{3,}')
_MULTI_SPACE_RE = re.compile(r'[ \t]{2,}')


def _clean_text(text: str) -> str:
    """Strip image markdown, HTML tags, and noise from scraped text."""
    text = _NOISE_RE.sub(' ', text)
    text = _MULTI_SPACE_RE.sub(' ', text)
    text = _MULTI_BLANK_RE.sub('\n\n', text)
    return text.strip()


# ─── CRITIC OUTPUT SCHEMA ─────────────────────────────────────────────────────

class CriticOutput(BaseModel):
    strengths:      List[str] = Field(description="Valid strengths of report")
    weaknesses:     List[str] = Field(description="Weaknesses or unsupported claims")
    hallucinations: List[str] = Field(description="Potential hallucinated statements")
    improvements:   List[str] = Field(description="Suggested improvements")
    score:          int        = Field(description="Quality score from 1-10")


# ─── CRITIC PROMPT ────────────────────────────────────────────────────────────

_CRITIC_TEMPLATE = """\
You are a strict AI research reviewer.

Verify the report ONLY against the source content provided.

RULES:
- Flag unsupported claims
- Detect hallucinations
- Reject invented statistics
- Reject unverifiable statements
- Be extremely strict

SOURCE CONTENT:
{source_content}

REPORT:
{report}

Return ONLY a valid JSON object — no markdown, no extra text — in exactly \
this structure:
{{
    "strengths":      ["<strength 1>", "<strength 2>"],
    "weaknesses":     ["<weakness 1>", "<weakness 2>"],
    "hallucinations": ["<hallucinated claim 1>"],
    "improvements":   ["<improvement suggestion 1>"],
    "score": <integer 1-10>
}}
"""

critic_prompt = PromptTemplate.from_template(_CRITIC_TEMPLATE)

_CRITIC_DEFAULTS: dict = {
    "strengths":      [],
    "weaknesses":     [],
    "hallucinations": [],
    "improvements":   [],
    "score":          0,
}


# ─── SAFE JSON PARSER ─────────────────────────────────────────────────────────

def _safe_parse_json(text: str, defaults: dict) -> dict:
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except Exception:
            pass
    start = text.find("{")
    end   = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start: end + 1])
        except Exception:
            pass
    logger.warning("Critic JSON parse fallback: returning defaults")
    return defaults


# ─── LAZY CRITIC CHAIN ────────────────────────────────────────────────────────
# Built on first use — a missing GOOGLE_API_KEY will not crash startup.

_critic_chain = None


def _make_llm(max_output_tokens: int = 2048) -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. "
            "Add it to your .env file or Render environment variables."
        )
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=api_key,
        temperature=TEMPERATURE,
        max_output_tokens=max_output_tokens,
    )


def _get_critic_chain():
    global _critic_chain
    if _critic_chain is None:
        llm = _make_llm(max_output_tokens=2048)
        _critic_chain = critic_prompt | llm | StrOutputParser()
    return _critic_chain


# ─── NO-OP CALLBACKS ──────────────────────────────────────────────────────────

def _noop_step(step: str, status: str) -> None:
    pass

def _noop_log(msg: str, level: str = "info") -> None:
    pass


# ─── CONTENT VALIDATION ───────────────────────────────────────────────────────

def is_valid_content(text: str, min_words: int = MIN_WORDS) -> bool:
    if not text or len(text.split()) < min_words:
        return False
    noise = [
        "enable javascript", "cookies to continue", "please enable cookies",
        "access denied", "403 forbidden", "404 not found",
        "subscribe to read", "sign in to continue", "cloudflare",
    ]
    lower = text.lower()
    if any(n in lower for n in noise):
        return False
    # Reject content that is mostly navigation-menu lines (short ALL-CAPS words)
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if lines:
        nav_lines = sum(1 for l in lines if len(l) < 25 and l.upper() == l and l.isalpha())
        if nav_lines / len(lines) > 0.35:
            return False
    return True


# ─── FORMAT HELPERS ───────────────────────────────────────────────────────────

def _format_chunks_to_str(chunks) -> str:
    if isinstance(chunks, str):
        return chunks
    if not isinstance(chunks, list):
        return str(chunks)
    parts: List[str] = []
    for chunk in chunks:
        if isinstance(chunk, dict):
            if chunk.get("summary"):
                parts.append(chunk["summary"])
            for kp in chunk.get("key_points", []):
                if kp:
                    parts.append(f"- {kp}")
        else:
            parts.append(str(chunk))
    return "\n".join(parts) if parts else ""


def _format_report_to_markdown(report_data) -> str:
    if isinstance(report_data, str):
        return report_data.strip()
    if not isinstance(report_data, dict):
        return str(report_data).strip()

    lines: List[str] = []
    if title := report_data.get("title", "").strip():
        lines.append(f"# {title}\n")
    if intro := report_data.get("introduction", "").strip():
        lines.append(f"{intro}\n")
    if findings := report_data.get("key_findings", []):
        lines.append("## Key Findings\n")
        for f in findings:
            if f:
                lines.append(f"- {f}")
        lines.append("")
    if analysis := report_data.get("analysis", "").strip():
        lines.append(f"## Analysis\n\n{analysis}\n")
    if conclusion := report_data.get("conclusion", "").strip():
        lines.append(f"## Conclusion\n\n{conclusion}\n")

    return "\n".join(lines).strip() or "No report content generated."


# ─── SCRAPE SINGLE SOURCE ────────────────────────────────────────────────────

def scrape_single_source(result_item: dict, log_cb=None):
    _log = log_cb or _noop_log
    url  = result_item.get("link", "")
    if not url:
        return None

    # Priority 1 — Tavily raw_content (already fetched, no extra HTTP)
    raw = result_item.get("raw_content", "") or ""
    if raw.strip() and is_valid_content(raw):
        _log(f"Tavily content used: {url[:60]}", "info")
        return {"url": url, "content": _clean_text(raw[:5000])}

    # Priority 2 — HTTP scrape
    try:
        scraped = scrape_url(url)
    except Exception as exc:
        _log(f"Scrape exception for {url}: {exc}", "warn")
        snippet = result_item.get("snippet", "") or ""
        return {"url": url, "content": _clean_text(snippet)} if snippet.strip() else None

    if scraped.get("status") != "success":
        snippet = result_item.get("snippet", "") or ""
        return {"url": url, "content": _clean_text(snippet)} if snippet.strip() else None

    content = scraped.get("content", "")
    if not is_valid_content(content):
        return None

    _log(f"HTTP scraped OK: {url[:60]}", "info")
    return {"url": url, "content": _clean_text(content[:5000])}


# ─── PARALLEL SCRAPING ───────────────────────────────────────────────────────

def scrape_sources_parallel(results, log_cb=None):
    _log          = log_cb or _noop_log
    valid_sources: List[str] = []
    all_content   = ""

    items = [r for r in results if r.get("link")][:MAX_URLS_TO_SCRAPE]
    _log(f"Content retrieval for {len(items)} source(s)…", "info")

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            executor.submit(scrape_single_source, item, log_cb): item.get("link", "")
            for item in items
        }
        for future in as_completed(futures):
            url = futures[future]
            try:
                result = future.result(timeout=20)
            except FuturesTimeoutError:
                _log(f"Timeout: {url[:60]}", "warn")
                continue
            except Exception as exc:
                _log(f"Error: {exc}", "warn")
                continue

            if not result:
                continue
            if result["url"] not in valid_sources:
                valid_sources.append(result["url"])
            all_content += f"\n--- SOURCE: {result['url']} ---\n{result['content']}\n"
            if len(valid_sources) >= MAX_SOURCES:
                break

    _log(f"Content ready. {len(valid_sources)} usable source(s).", "info")
    return valid_sources, all_content


# ─── TOKEN-SAFE TRUNCATION ────────────────────────────────────────────────────

def truncate_content(text: str, max_chars: int = MAX_CONTENT_LENGTH) -> str:
    if len(text) > max_chars:
        logger.warning("Content truncated due to size")
        return text[:max_chars]
    return text


# ─── MAIN PIPELINE ────────────────────────────────────────────────────────────

def run_research_pipeline(
    query: str,
    step_callback: Optional[Callable[[str, str], None]] = None,
    log_callback:  Optional[Callable[[str, str], None]] = None,
) -> dict:
    """
    Run the full 5-stage research pipeline.

    Returns a dict with keys:
        query, report, sources, review, processed_content, metadata, [error]
    Never returns None, never raises.
    """
    _step = step_callback or _noop_step
    _log  = log_callback  or _noop_log

    start_time = time.time()
    _log(f"Pipeline started for: {query}", "info")

    def _abort(reason: str) -> dict:
        elapsed = round(time.time() - start_time, 2)
        _log(f"Pipeline aborted: {reason}", "error")
        return {
            "query":             query,
            "error":             reason,
            "report":            f"**Research failed:** {reason}",
            "sources":           [],
            "review":            _CRITIC_DEFAULTS.copy(),
            "processed_content": "",
            "metadata": {
                "source_count":        0,
                "content_length":      0,
                "execution_time_sec":  elapsed,
            },
        }

    state: dict = {"query": query}

    # ── Stage 1 — Search ─────────────────────────────────────────────────────
    _step("search", "running")
    _log("Search agent activated…", "info")
    try:
        search_results = search_agent(query)
    except Exception:
        tb = traceback.format_exc()
        _log(f"Search agent raised:\n{tb}", "error")
        _step("search", "error")
        return _abort("Search agent failed: " + tb.splitlines()[-1])

    if not isinstance(search_results, dict):
        _step("search", "error")
        return _abort("Search agent returned unexpected type.")

    results = search_results.get("results", [])
    if not results:
        _step("search", "error")
        return _abort("No search results returned for this query.")

    _log(f"Search returned {len(results)} result(s).", "info")
    state["search_results"] = search_results
    _step("search", "done")

    # ── Stage 2 — Scrape ─────────────────────────────────────────────────────
    _step("scrape", "running")
    _log("Scrape agent activated…", "info")
    try:
        sources, raw_content = scrape_sources_parallel(results, log_cb=_log)
    except Exception:
        tb = traceback.format_exc()
        _log(f"Scrape stage raised:\n{tb}", "error")
        _step("scrape", "error")
        return _abort("Scrape stage failed: " + tb.splitlines()[-1])

    state["sources"] = sources
    if not raw_content.strip():
        _step("scrape", "error")
        return _abort("No usable content scraped from any source.")

    raw_content = truncate_content(raw_content)
    _log(f"Content ready — {len(raw_content)} chars from {len(sources)} source(s).", "info")
    _step("scrape", "done")

    # ── Stage 3 — Reader ─────────────────────────────────────────────────────
    _step("reader", "running")
    _log("Reader agent processing content…", "info")
    try:
        processed_chunks = process_content(raw_content)
    except Exception:
        tb = traceback.format_exc()
        _log(f"Reader agent raised:\n{tb}", "error")
        _step("reader", "error")
        return _abort("Reader agent failed: " + tb.splitlines()[-1])

    if not processed_chunks:
        _step("reader", "error")
        return _abort("Reader agent returned empty content.")

    processed_content_str = _format_chunks_to_str(processed_chunks)
    if not processed_content_str.strip():
        _step("reader", "error")
        return _abort("Reader agent produced no usable text.")

    state["processed_content"] = processed_content_str
    _log(f"Reader agent complete. {len(processed_content_str)} chars extracted.", "info")
    _step("reader", "done")

    # ── Stage 4 — Writer ─────────────────────────────────────────────────────
    _step("writer", "running")
    _log("Writer agent composing report…", "info")
    try:
        report_raw = generate_report(processed_content_str, tuple(sources))
    except Exception:
        tb = traceback.format_exc()
        _log(f"Writer agent raised:\n{tb}", "error")
        _step("writer", "error")
        return _abort("Writer agent failed: " + tb.splitlines()[-1])

    report = _format_report_to_markdown(report_raw)
    if not report.strip():
        report = "Report generation returned empty content."

    state["report"] = report
    _log("Writer agent complete. Report generated.", "info")
    _step("writer", "done")

    # ── Stage 5 — Critic ─────────────────────────────────────────────────────
    _step("critic", "running")
    _log("Critic agent reviewing report…", "info")
    review = _CRITIC_DEFAULTS.copy()

    try:
        raw_critic = _get_critic_chain().invoke({
            "report":         str(report)[:5000],
            "source_content": raw_content[:5000],
        })
        review = _safe_parse_json(raw_critic, _CRITIC_DEFAULTS.copy())
        _log(f"Critic review complete. Quality score: {review.get('score', 0)}/10.", "info")
        _step("critic", "done")
    except Exception as exc:
        _log(f"Critic agent failed (non-fatal) [{type(exc).__name__}]: {exc}", "warn")
        _step("critic", "error")

    state["review"] = review

    # ── Metadata ─────────────────────────────────────────────────────────────
    elapsed = round(time.time() - start_time, 2)
    state["metadata"] = {
        "source_count":       len(sources),
        "content_length":     len(processed_content_str),
        "execution_time_sec": elapsed,
    }

    _log(f"Pipeline completed in {elapsed}s ✓", "info")
    return state
