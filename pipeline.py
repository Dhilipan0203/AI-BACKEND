"""
pipeline.py — main research pipeline orchestrator
Fixed v3.0:
  - generate_report() returns dict → _format_report_to_markdown() converts to markdown string.
  - process_content() returns List[dict] → _format_chunks_to_str() converts to plain string
    before passing to the writer and before storing in state.
  - state["report"] is always a non-empty markdown string on success.
  - state["processed_content"] is always a string on success.
  - Added optional step_callback(step_name, status) for live UI progress updates.
  - Added optional log_callback(message, level) for live execution log streaming.
  - run_research_pipeline() ALWAYS returns a dict (never None, never raises).
  - Safe fallback return on every early-exit path.
  - Granular per-stage logging throughout the pipeline.
  - Python 3.8 compat: List[str] used throughout (not list[str]).
  - Lazy LLM + critic-chain initialisation preserved (no ChatGroq at import time).
"""

from agents import (
    search_agent,
    process_content,
    generate_report,
)

from tools import scrape_url

from dotenv import load_dotenv

from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed,
    TimeoutError as FuturesTimeoutError,
)

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from pydantic import BaseModel, Field

from typing import List, Optional, Callable

import json
import logging
import os
import re
import time
import traceback


# ---------------------------------
# ENV + LOGGING
# ---------------------------------

load_dotenv()

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ---------------------------------
# CRITIC OUTPUT SCHEMA
# List[str] used instead of list[str] for Python 3.8 compat
# ---------------------------------

class CriticOutput(BaseModel):
    strengths: List[str] = Field(description="Valid strengths of report")
    weaknesses: List[str] = Field(description="Weaknesses or unsupported claims")
    hallucinations: List[str] = Field(description="Potential hallucinated statements")
    improvements: List[str] = Field(description="Suggested improvements")
    score: int = Field(description="Quality score from 1-10")


# ---------------------------------
# CRITIC PROMPT TEMPLATE
# Braces inside the example JSON block are escaped ({{ / }})
# so PromptTemplate doesn't treat them as input variables.
# ---------------------------------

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
    "strengths": ["<strength 1>", "<strength 2>"],
    "weaknesses": ["<weakness 1>", "<weakness 2>"],
    "hallucinations": ["<hallucinated claim 1>"],
    "improvements": ["<improvement suggestion 1>"],
    "score": <integer 1-10>
}}
"""

critic_prompt = PromptTemplate.from_template(_CRITIC_TEMPLATE)

_CRITIC_DEFAULTS = {
    "strengths": [],
    "weaknesses": [],
    "hallucinations": [],
    "improvements": [],
    "score": 0,
}


# ---------------------------------
# SAFE JSON PARSER
# ---------------------------------

def _safe_parse_json(text: str, defaults: dict) -> dict:
    """Extract a JSON object from raw LLM text with multiple fallbacks."""
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except Exception:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except Exception:
            pass

    logger.warning("Critic JSON parse fallback: returning defaults")
    return defaults


# ---------------------------------
# LAZY LLM + CRITIC CHAIN FACTORY
# ChatGroq is built on first use — not at import time.
# ---------------------------------

_critic_chain = None


def _make_llm() -> ChatGroq:
    """Create a ChatGroq instance; raises RuntimeError on missing key."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. "
            "Add it to your .env file or environment variables."
        )
    return ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=api_key,
        temperature=0,
        max_tokens=1800,
    )


def _get_critic_chain():
    global _critic_chain
    if _critic_chain is None:
        llm = _make_llm()
        _critic_chain = critic_prompt | llm | StrOutputParser()
    return _critic_chain


# ---------------------------------
# CONFIG
# ---------------------------------

MAX_SOURCES = 3
MAX_CONTENT_LENGTH = 5000
MIN_WORDS = 30
MAX_URLS_TO_SCRAPE = 3


# ---------------------------------
# NO-OP CALLBACKS (used when none provided)
# These make the pipeline safe to call without UI hooks.
# ---------------------------------

def _noop_step(step: str, status: str) -> None:
    pass


def _noop_log(msg: str, level: str = "info") -> None:
    pass


# ---------------------------------
# CONTENT VALIDATION
# ---------------------------------

def is_valid_content(text, min_words: int = MIN_WORDS) -> bool:
    if not text:
        return False
    if len(text.split()) < min_words:
        return False
    noise_phrases = [
        "enable javascript",
        "cookies to continue",
        "please enable cookies",
        "access denied",
        "403 forbidden",
        "404 not found",
        "subscribe to read",
        "sign in to continue",
        "cloudflare",
    ]
    lower = text.lower()
    for phrase in noise_phrases:
        if phrase in lower:
            return False
    return True


# ---------------------------------
# FORMAT HELPERS
# These convert agent outputs (dicts / lists) to clean strings
# so state["report"] and state["processed_content"] are always strings.
# ---------------------------------

def _format_chunks_to_str(chunks) -> str:
    """
    Convert process_content() output (List[dict]) to a single string.
    Each chunk dict has keys: summary, key_points.
    Falls through gracefully for unexpected types.
    """
    if isinstance(chunks, str):
        return chunks
    if not isinstance(chunks, list):
        return str(chunks)

    parts: List[str] = []
    for chunk in chunks:
        if isinstance(chunk, dict):
            summary = chunk.get("summary", "")
            if summary:
                parts.append(summary)
            for kp in chunk.get("key_points", []):
                if kp:
                    parts.append(f"- {kp}")
        else:
            parts.append(str(chunk))

    return "\n".join(parts) if parts else ""


def _format_report_to_markdown(report_data) -> str:
    """
    Convert generate_report() output (dict with title/introduction/etc.)
    to a properly formatted markdown string.
    Falls through gracefully if report_data is already a string.
    """
    if isinstance(report_data, str):
        return report_data.strip()
    if not isinstance(report_data, dict):
        return str(report_data).strip()

    lines: List[str] = []

    title = report_data.get("title", "").strip()
    if title:
        lines.append(f"# {title}\n")

    introduction = report_data.get("introduction", "").strip()
    if introduction:
        lines.append(f"{introduction}\n")

    key_findings = report_data.get("key_findings", [])
    if key_findings:
        lines.append("## Key Findings\n")
        for finding in key_findings:
            if finding:
                lines.append(f"- {finding}")
        lines.append("")

    analysis = report_data.get("analysis", "").strip()
    if analysis:
        lines.append(f"## Analysis\n\n{analysis}\n")

    conclusion = report_data.get("conclusion", "").strip()
    if conclusion:
        lines.append(f"## Conclusion\n\n{conclusion}\n")

    return "\n".join(lines).strip() or "No report content generated."


# ---------------------------------
# SCRAPE SINGLE SOURCE
# ---------------------------------

def scrape_single_source(result_item: dict, log_cb=None):
    """
    Try to get usable content for one search result.

    Priority:
      1. raw_content from Tavily (already fetched, no extra HTTP call)
      2. HTTP scrape via scrape_url()

    Returns {"url": ..., "content": ...} or None.
    """
    _log = log_cb or _noop_log
    url = result_item.get("link", "")
    if not url:
        return None

    # --- Priority 1: Tavily raw_content ---
    raw = result_item.get("raw_content", "") or ""
    if raw.strip() and is_valid_content(raw):
        _log(f"Tavily content used: {url[:60]}", "info")
        return {"url": url, "content": raw[:2000]}

    # --- Priority 2: fall back to HTTP scrape ---
    try:
        scraped = scrape_url(url)
    except Exception as exc:
        _log(f"Scrape exception for {url}: {exc}", "warn")
        # Last resort: use Tavily snippet even if short
        snippet = result_item.get("snippet", "") or ""
        if snippet.strip():
            _log(f"Using snippet fallback: {url[:60]}", "warn")
            return {"url": url, "content": snippet}
        return None

    if scraped.get("status") != "success":
        _log(f"Scrape failed ({scraped.get('status', '?')}): {url}", "warn")
        snippet = result_item.get("snippet", "") or ""
        if snippet.strip():
            _log(f"Using snippet fallback: {url[:60]}", "warn")
            return {"url": url, "content": snippet}
        return None

    content = scraped.get("content", "")
    if not is_valid_content(content):
        _log(f"Low-quality content rejected: {url}", "warn")
        return None

    _log(f"HTTP scraped OK: {url[:60]}", "info")
    return {"url": url, "content": content[:2000]}


# ---------------------------------
# PARALLEL SCRAPING
# ---------------------------------

def scrape_sources_parallel(results, log_cb=None):
    _log = log_cb or _noop_log
    valid_sources: List[str] = []
    all_content = ""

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
            all_content += (
                f"\n--- SOURCE: {result['url']} ---\n{result['content']}\n"
            )
            if len(valid_sources) >= MAX_SOURCES:
                break

    _log(f"Content ready. {len(valid_sources)} usable source(s).", "info")
    return valid_sources, all_content


# ---------------------------------
# TOKEN SAFE TRUNCATION
# ---------------------------------

def truncate_content(text: str, max_chars: int = MAX_CONTENT_LENGTH) -> str:
    if len(text) <= max_chars:
        return text
    logger.warning("Content truncated due to size")
    return text[:max_chars]


# ---------------------------------
# MAIN PIPELINE
# Now accepts optional callbacks for live UI updates.
# ALWAYS returns a dict — never raises, never returns None.
# ---------------------------------

def run_research_pipeline(
    query: str,
    step_callback: Optional[Callable[[str, str], None]] = None,
    log_callback: Optional[Callable[[str, str], None]] = None,
) -> dict:
    """
    Run the full 5-stage research pipeline.

    Parameters
    ----------
    query         : Research topic / question.
    step_callback : Called as step_callback(step_name, status) where
                    step_name ∈ {search, scrape, reader, writer, critic} and
                    status    ∈ {running, done, error}.
    log_callback  : Called as log_callback(message, level) where
                    level ∈ {info, warn, error, data}.

    Returns
    -------
    dict with keys: query, report, sources, review, processed_content,
                    metadata, [error].  Never None.
    """
    _step = step_callback or _noop_step
    _log = log_callback or _noop_log

    start_time = time.time()
    _log(f"Pipeline started for: {query}", "info")

    def _abort(reason: str) -> dict:
        elapsed = round(time.time() - start_time, 2)
        _log(f"Pipeline aborted: {reason}", "error")
        return {
            "query": query,
            "error": reason,
            "report": f"**Research failed:** {reason}",
            "sources": [],
            "review": _CRITIC_DEFAULTS.copy(),
            "processed_content": "",
            "metadata": {
                "source_count": 0,
                "content_length": 0,
                "execution_time_sec": elapsed,
            },
        }

    state: dict = {"query": query}

    # =========================================================================
    # STAGE 1 — SEARCH
    # =========================================================================
    _step("search", "running")
    _log("Search agent activated…", "info")

    try:
        search_results = search_agent(query)
    except Exception:
        tb = traceback.format_exc()
        _log(f"Search agent raised an exception:\n{tb}", "error")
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

    # =========================================================================
    # STAGE 2 — SCRAPE
    # =========================================================================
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

    # =========================================================================
    # STAGE 3 — READER (process_content)
    # =========================================================================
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

    # Convert List[dict] → plain string for writer input and UI display
    processed_content_str = _format_chunks_to_str(processed_chunks)
    if not processed_content_str.strip():
        _step("reader", "error")
        return _abort("Reader agent produced no usable text.")

    state["processed_content"] = processed_content_str
    _log(f"Reader agent complete. {len(processed_content_str)} chars extracted.", "info")
    _step("reader", "done")

    # =========================================================================
    # STAGE 4 — WRITER (generate_report)
    # =========================================================================
    _step("writer", "running")
    _log("Writer agent composing report…", "info")

    try:
        report_raw = generate_report(
            processed_content_str,
            tuple(sources),  # tuple is hashable; generate_report accepts sequences
        )
    except Exception:
        tb = traceback.format_exc()
        _log(f"Writer agent raised:\n{tb}", "error")
        _step("writer", "error")
        return _abort("Writer agent failed: " + tb.splitlines()[-1])

    # Convert dict output → formatted markdown string
    report = _format_report_to_markdown(report_raw)
    if not report.strip():
        report = "Report generation returned empty content."

    state["report"] = report
    _log("Writer agent complete. Report generated.", "info")
    _step("writer", "done")

    # =========================================================================
    # STAGE 5 — CRITIC
    # =========================================================================
    _step("critic", "running")
    _log("Critic agent reviewing report…", "info")

    review = _CRITIC_DEFAULTS.copy()

    try:
        raw_critic = _get_critic_chain().invoke(
            {
                "report": str(report)[:3000],
                "source_content": raw_content[:3000],
            }
        )
        review = _safe_parse_json(raw_critic, _CRITIC_DEFAULTS.copy())
        score = review.get("score", 0)
        _log(f"Critic review complete. Quality score: {score}/10.", "info")
        _step("critic", "done")
    except Exception as exc:
        _log(f"Critic agent failed (non-fatal): {exc}", "warn")
        _step("critic", "error")
        # Critic failure is non-fatal; continue with defaults

    state["review"] = review

    # =========================================================================
    # CLEANUP + METADATA
    # =========================================================================
    elapsed = round(time.time() - start_time, 2)
    state["metadata"] = {
        "source_count": len(sources),
        "content_length": len(processed_content_str),
        "execution_time_sec": elapsed,
    }

    _log(f"Pipeline completed in {elapsed}s ✓", "info")
    return state
