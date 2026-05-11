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

# Step 1 — strip HTML, image markdown, source separators
_NOISE_RE_A = re.compile(
    r'!\[[^\]]{0,200}\]\([^)]{0,500}\)'   # ![alt](url)
    r'|!\[[^\]]{0,200}\]\[[^\]]{0,200}\]'  # ![alt][ref]
    r'|---\s*SOURCE:.*?---'                # --- SOURCE: url ---
    r'|<[a-zA-Z/][^>]{0,300}>',            # HTML tags
    re.IGNORECASE | re.DOTALL,
)

# Step 2 — remove ALL markdown links entirely (both nav and inline)
_MD_LINK_RE   = re.compile(r'\[[^\]]{0,300}\]\([^)]{0,500}\)', re.DOTALL)

# Step 3 — remove bare URLs
_BARE_URL_RE  = re.compile(r'https?://\S+')

# Step 4 — website UI boilerplate lines to drop entirely
_UI_LINES_RE  = re.compile(
    r'^(?:COMMents?|READ\s+LATER|SEE\s+ALL|Remove|Share|Tweet|Pin\s+It|'
    r'Save|Print|Email\s+this|Follow\s+us|Subscribe|Sign\s+(?:in|up)|'
    r'Log\s+in|Newsletter|Breaking\s+News|Trending|Most\s+Read|'
    r'Also\s+Read|Related\s+Articles?|Advertisement|Sponsored|'
    r'Photo\s+Credit\s*:.*|.*\|\s*Photo\s+Credit.*|'
    r'\d+\s+MINS?\s+READ|Published\s*:.*IST.*|'
    r'Updated\s*:.*IST.*)\s*$',
    re.IGNORECASE | re.MULTILINE,
)


def _clean_chunk(text: str, max_len: int = 800) -> str:
    text = _NOISE_RE_A.sub(' ', text)
    text = _MD_LINK_RE.sub(' ', text)
    text = _BARE_URL_RE.sub(' ', text)
    text = _UI_LINES_RE.sub('', text)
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

MAX_RESULTS       = 5
CHUNK_SIZE        = 2500
MAX_CHUNKS        = 4
MAX_SOURCE_LENGTH = 10000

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
You are a professional research analyst. Write a comprehensive, detailed, well-structured \
research report using ONLY the verified information provided below.

STRICT RULES:
- Use ONLY the information in the RESEARCH DATA section — no outside knowledge
- Do NOT invent statistics, quotes, or facts not present in the data
- Write in clean, fluent English prose — NO navigation menus, NO UI buttons, NO "COMMents"
- Do NOT reproduce website UI text (READ LATER, SEE ALL, Subscribe, etc.)
- Do NOT include raw URLs, image tags, or source-separator markers in the report body
- Be THOROUGH — each section should have substantial content
- If data is limited, say so clearly rather than padding with noise

RESEARCH DATA:
{data}

Write the complete research report now in clean Markdown. \
Fill every section with real, detailed content from the data above:

# [Write a specific, descriptive title about this exact topic]

[Write a strong 3-5 sentence introduction that sets the context and summarises \
what this research covers and why it matters.]

## Key Findings

- [Specific, detailed finding from the data]
- [Specific, detailed finding from the data]
- [Specific, detailed finding from the data]
- [Add every additional finding the data supports — aim for 5-7 points]

## Detailed Analysis

[Write 3-5 thorough paragraphs analysing the topic in depth. Cover context, \
background, significance, implications, and any contrasting viewpoints found in the data. \
Each paragraph should be at least 3-4 sentences.]

## Conclusion

[Write 3-4 sentences summarising the main takeaways and their significance.]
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

def _strip_nav_noise(text: str) -> str:
    """Final pass: remove any remaining UI/nav noise from LLM output."""
    text = _MD_LINK_RE.sub(' ', text)        # drop any leftover markdown links
    text = _BARE_URL_RE.sub('', text)        # drop bare URLs
    text = _UI_LINES_RE.sub('', text)        # drop UI boilerplate lines
    # Drop broken link fragments
    text = re.sub(r'\]\([^)]*\)', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def generate_report(processed_data: str, sources) -> str:
    """
    Produce a clean Markdown research report from processed content.
    Returns a plain markdown string. Sources are appended after the LLM call
    so the template only needs one variable {data} — no double-variable issues.
    """
    logger.warning("Writer Agent started")

    source_list  = list(sources)[:5] if sources else []
    sources_md   = "\n".join(f"- {u}" for u in source_list) or "No sources available"

    def _with_sources(body: str) -> str:
        return f"{body.rstrip()}\n\n## Sources\n\n{sources_md}"

    if not processed_data or not processed_data.strip():
        return _with_sources(
            "# Research Report\n\n"
            "Insufficient data was retrieved for this query. "
            "Please try rephrasing your question."
        )

    # Deep-clean before sending to Writer
    compact_data = _clean_chunk(str(processed_data), max_len=6000)
    compact_data = _strip_nav_noise(compact_data)

    if not compact_data.strip():
        return _with_sources(
            "# Research Report\n\n"
            "The retrieved sources did not contain enough readable content."
        )

    try:
        chain  = _make_writer_chain()
        report = chain.invoke({"data": compact_data})
        report = report.strip()

        # If Gemini accidentally returned JSON, convert gracefully
        if report.lstrip().startswith("{"):
            parsed = _safe_parse_json(report, {})
            if parsed.get("title"):
                parts = [f"# {parsed['title']}"]
                if parsed.get("introduction"):
                    parts.append(f"\n{parsed['introduction']}")
                if parsed.get("key_findings"):
                    parts.append("\n## Key Findings")
                    for f in parsed["key_findings"]:
                        parts.append(f"- {f}")
                if parsed.get("analysis"):
                    parts.append(f"\n## Detailed Analysis\n\n{parsed['analysis']}")
                if parsed.get("conclusion"):
                    parts.append(f"\n## Conclusion\n\n{parsed['conclusion']}")
                report = "\n".join(parts)

        # Final safety pass — strip any UI noise Gemini echoed from the data
        report = _strip_nav_noise(report)

        if not report.strip():
            return _with_sources(f"# Research Report\n\n{compact_data[:1000]}")

        logger.warning("Writer Agent completed — %d chars", len(report))
        return _with_sources(report)

    except Exception as exc:
        logger.error("Writer LLM error (%s): %s", type(exc).__name__, exc)
        clean = _strip_nav_noise(compact_data)
        return _with_sources(
            f"# Research Report\n\n{clean[:1200]}"
        )


# ─── SELF-TEST ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = search_agent("Latest AI trends in 2026")
    print("\nSEARCH RESULTS:\n", results)
    if results.get("status") == "success" and results.get("results"):
        print("\nAGENTS READY FOR PIPELINE\n")
