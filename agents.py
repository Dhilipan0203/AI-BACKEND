"""
agents.py — Reader and Writer agent chains (Google Gemini backend)

Model: gemini-2.0-flash
  - Production-stable, fast, no thinking-mode conflicts.
  - Supports temperature=0.2 without API errors.
  - Fits comfortably within the 55 s Vercel proxy timeout.

Resilience improvements over previous version:
  - process_content() never returns [] on LLM failure — raw-text fallback
    ensures the pipeline always has something to write about.
  - Actual exception text is now surfaced in logs (was silently swallowed).
  - generate_report() similarly falls back gracefully.
"""

from dotenv import load_dotenv
import os
import logging
import json
import re

from typing import List

from functools import lru_cache

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from pydantic import BaseModel, Field

from tools import web_search


# ─── CONTENT CLEANER ─────────────────────────────────────────────────────────

_NOISE_RE_A = re.compile(
    r'!\[[^\]]{0,200}\]\([^)]{0,500}\)'   # ![alt](url)
    r'|!\[[^\]]{0,200}\]\[[^\]]{0,200}\]'  # ![alt][ref]
    r'|---\s*SOURCE:.*?---'                # --- SOURCE: url ---
    r'|<[a-zA-Z/][^>]{0,300}>',            # HTML tags
    re.IGNORECASE | re.DOTALL,
)


def _clean_chunk(text: str, max_len: int = 600) -> str:
    text = _NOISE_RE_A.sub(' ', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()[:max_len]


# ─── ENV + LOGGING ────────────────────────────────────────────────────────────

load_dotenv()

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


# ─── CONFIG ───────────────────────────────────────────────────────────────────

MAX_RESULTS       = 3
CHUNK_SIZE        = 2000
MAX_CHUNKS        = 3
MAX_SOURCE_LENGTH = 6000

# gemini-2.0-flash: stable, fast, no thinking-mode temperature conflict.
# gemini-2.5-pro has mandatory thinking that requires temperature=1 — not used.
GEMINI_MODEL = "gemini-2.0-flash"
TEMPERATURE  = 0.2


# ─── OUTPUT SCHEMAS ───────────────────────────────────────────────────────────

class ReaderOutput(BaseModel):
    summary:    str       = Field(description="Clean summarized research content")
    key_points: List[str] = Field(description="Important extracted points")


class WriterOutput(BaseModel):
    title:        str       = Field(description="Research report title")
    introduction: str       = Field(description="Introduction section")
    key_findings: List[str] = Field(description="Key findings list")
    analysis:     str       = Field(description="Detailed analysis")
    conclusion:   str       = Field(description="Final conclusion")
    sources:      List[str] = Field(description="Source references")


# ─── SAFE JSON PARSER ─────────────────────────────────────────────────────────

def _safe_parse_json(text: str, defaults: dict) -> dict:
    """Extract a JSON object from LLM output with multiple fallback strategies."""
    # 1 — strip ```json … ``` fences
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except Exception:
            pass

    # 2 — find outermost { … }
    start = text.find("{")
    end   = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start: end + 1])
        except Exception:
            pass

    logger.warning("JSON parse fallback: returning defaults")
    return defaults


_READER_DEFAULTS = {"summary": "", "key_points": []}
_WRITER_DEFAULTS = {
    "title":        "Research Report",
    "introduction": "",
    "key_findings": [],
    "analysis":     "",
    "conclusion":   "",
    "sources":      [],
}


# ─── PROMPT TEMPLATES ─────────────────────────────────────────────────────────

_READER_TEMPLATE = """\
You are a research extraction system.

ONLY extract information directly present in the provided source content.

RULES:
- Do NOT use outside knowledge
- Do NOT hallucinate or invent facts
- Remove noise and irrelevant content
- Keep only meaningful research insights
- Keep output concise

SOURCE CONTENT:
{content}

Return ONLY a valid JSON object — no markdown, no extra text — in exactly \
this structure:
{{
    "summary": "<concise paragraph summarising the content>",
    "key_points": [
        "<important point 1>",
        "<important point 2>",
        "<important point 3>"
    ]
}}
"""

_WRITER_TEMPLATE = """\
You are a professional research analyst. Write a detailed, well-structured research report \
using ONLY the verified information provided below.

STRICT RULES:
- Use ONLY the data provided — no external knowledge, no invented facts or statistics
- Write clean, readable English prose — no navigation menus, no cookie notices, no ads
- Do NOT reproduce website navigation items (HOME, WORLD, BUSINESS, etc.)
- Do NOT include image tags, raw URLs in paragraphs, or "--- SOURCE ---" markers
- If data is thin, say so honestly rather than padding with noise
- Every claim must come directly from the research data

VERIFIED RESEARCH DATA:
{data}

SOURCE URLS:
{sources}

Write the complete research report in clean Markdown using EXACTLY this structure \
(fill every section with real content from the data above):

# [Write a specific, descriptive title about this topic]

[Write 2-3 sentences introducing the topic and what the research covers]

## Key Findings

- [Specific finding directly from the research data]
- [Specific finding directly from the research data]
- [Specific finding directly from the research data]
- [Add more findings if the data supports them]

## Detailed Analysis

[Write 2-4 paragraphs of in-depth analysis based strictly on the research data. \
Explain context, significance, and implications.]

## Conclusion

[Write 2-3 sentences summarising the main takeaways from the research.]

## Sources

{sources}
"""

reader_prompt = PromptTemplate.from_template(_READER_TEMPLATE)
writer_prompt = PromptTemplate.from_template(_WRITER_TEMPLATE)

# Writer chain is NOT cached globally — recreate each call to avoid stale errors
def _make_writer_chain():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set.")
    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=api_key,
        temperature=0.3,          # slightly higher = better prose
        max_output_tokens=4096,
    )
    return writer_prompt | llm | StrOutputParser()


# ─── LAZY LLM + CHAIN FACTORY ─────────────────────────────────────────────────
# Built on first use — a missing GOOGLE_API_KEY will NOT crash startup.

_reader_chain = None


def _make_llm(max_output_tokens: int = 2048) -> ChatGoogleGenerativeAI:
    """Create a ChatGoogleGenerativeAI instance.
    Raises RuntimeError with a clear message if GOOGLE_API_KEY is absent."""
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


def _get_reader_chain():
    global _reader_chain
    if _reader_chain is None:
        _reader_chain = reader_prompt | _make_llm(max_output_tokens=2048) | StrOutputParser()
    return _reader_chain


# ─── SEARCH CACHE ─────────────────────────────────────────────────────────────

@lru_cache(maxsize=32)
def cached_search(query: str, max_results: int) -> dict:
    return web_search(query, max_results=max_results)


# ─── SEARCH AGENT ─────────────────────────────────────────────────────────────

def search_agent(query: str, max_results: int = MAX_RESULTS) -> dict:
    logger.warning("Search started: %s", query)
    results = cached_search(f"{query} research overview", max_results)
    logger.warning("Search completed")
    return results


# ─── CHUNKING ─────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE) -> List[str]:
    if not text:
        return []
    text   = text[:MAX_SOURCE_LENGTH]
    chunks = [text[i: i + chunk_size] for i in range(0, len(text), chunk_size)]
    return chunks[:MAX_CHUNKS]


# ─── PROCESS CONTENT (Reader Agent) ──────────────────────────────────────────

def process_content(content: str) -> list:
    """
    Extract summaries and key points from raw scraped content.

    Resilience: if the LLM call fails for a chunk, a raw-text fallback is
    used so the pipeline never aborts with an empty result.
    """
    logger.warning("Reader processing started")
    chunks = chunk_text(content)
    if not chunks:
        return []

    processed_chunks = []
    for idx, chunk in enumerate(chunks):
        logger.warning("Chunk %d/%d", idx + 1, len(chunks))
        try:
            raw    = _get_reader_chain().invoke({"content": chunk})
            parsed = _safe_parse_json(raw, _READER_DEFAULTS.copy())

            summary    = parsed.get("summary", "").strip()
            key_points = parsed.get("key_points", [])

            # If LLM returned empty content fall back to raw text (cleaned)
            if not summary and not key_points:
                logger.warning("Chunk %d: LLM returned empty — using raw fallback", idx + 1)
                summary = _clean_chunk(chunk)

            processed_chunks.append({"summary": summary, "key_points": key_points})

        except Exception as exc:
            # Surface the real error, then fall back to cleaned raw text
            logger.error("Chunk %d LLM error (%s): %s", idx + 1, type(exc).__name__, exc)
            processed_chunks.append({
                "summary":    _clean_chunk(chunk),
                "key_points": [],
            })

    logger.warning("Reader processing completed — %d chunk(s)", len(processed_chunks))
    return processed_chunks


# ─── GENERATE REPORT (Writer Agent) ──────────────────────────────────────────

_NAV_NOISE_RE = re.compile(
    r'^(?:HOME|WORLD|INDIA|BUSINESS|SPORT|HEALTH|TECH|POLITICS|SCIENCE|'
    r'ENTERTAINMENT|MAGAZINE|DEFENCE|MIDDLE\s*EAST|SUBSCRIBE|MENU|LOGIN|'
    r'SIGN\s*IN|SEARCH|ABOUT|CONTACT|FOLLOW\s*US)\s*$',
    re.IGNORECASE | re.MULTILINE,
)


def _strip_nav_noise(text: str) -> str:
    """Remove website navigation lines and broken markdown link fragments."""
    # Remove nav menu lines
    text = _NAV_NOISE_RE.sub('', text)
    # Remove plain markdown links [text](url) — keep text only
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    # Remove broken link fragments like ](url "title")
    text = re.sub(r'\]\([^)]*\)', '', text)
    # Remove bare http(s) URLs
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def generate_report(processed_data: str, sources) -> str:
    """
    Produce a clean Markdown research report from processed content.
    Returns a plain string (not a dict) — pipeline._format_report_to_markdown
    passes strings through unchanged.
    """
    logger.warning("Writer Agent started")

    compact_sources_str = "\n".join(list(sources)[:3]) if sources else "No sources available"

    if not processed_data or not processed_data.strip():
        return (
            "# Research Report\n\n"
            "Insufficient data was retrieved for this query. "
            "Please try rephrasing your question.\n\n"
            f"## Sources\n\n{compact_sources_str}"
        )

    # Clean the processed data before sending to Writer
    compact_data = _strip_nav_noise(
        _clean_chunk(str(processed_data), max_len=4500)
    )

    if not compact_data.strip():
        return (
            "# Research Report\n\n"
            "The retrieved sources did not contain enough readable content for this query.\n\n"
            f"## Sources\n\n{compact_sources_str}"
        )

    try:
        # Fresh chain each call — avoids stale cached chain after prior errors
        chain  = _make_writer_chain()
        report = chain.invoke({
            "data":    compact_data,
            "sources": compact_sources_str,
        })
        report = report.strip()

        # If Gemini accidentally returned JSON, convert it gracefully
        if report.startswith("{"):
            parsed = _safe_parse_json(report, {})
            if parsed.get("title"):
                lines = [f"# {parsed['title']}"]
                if parsed.get("introduction"):
                    lines.append(f"\n{parsed['introduction']}")
                if parsed.get("key_findings"):
                    lines.append("\n## Key Findings")
                    for f in parsed["key_findings"]:
                        lines.append(f"- {f}")
                if parsed.get("analysis"):
                    lines.append(f"\n## Detailed Analysis\n\n{parsed['analysis']}")
                if parsed.get("conclusion"):
                    lines.append(f"\n## Conclusion\n\n{parsed['conclusion']}")
                lines.append(f"\n## Sources\n\n{compact_sources_str}")
                report = "\n".join(lines)

        # Final safety strip — remove any navigation noise Gemini might echo
        report = _strip_nav_noise(report)

        logger.warning("Writer Agent completed — %d chars", len(report))
        return report if report.strip() else (
            f"# Research Report\n\n{compact_data[:800]}\n\n## Sources\n\n{compact_sources_str}"
        )

    except Exception as exc:
        logger.error("Writer LLM error (%s): %s", type(exc).__name__, exc)
        # Clean fallback — show the best summary text we have
        clean = _strip_nav_noise(compact_data)
        return (
            f"# Research Summary\n\n"
            f"{clean[:600]}\n\n"
            f"## Sources\n\n{compact_sources_str}"
        )


# ─── SELF-TEST ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = search_agent("Latest AI trends in 2026")
    print("\nSEARCH RESULTS:\n", results)
    if results.get("status") == "success" and results.get("results"):
        print("\nAGENTS READY FOR PIPELINE\n")
