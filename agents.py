"""
agents.py — Reader and Writer agent chains (Google Gemini backend)

All Groq/llama references removed.  Replaced with ChatGoogleGenerativeAI
using gemini-2.5-pro at temperature=0.2 for low hallucination.

Architecture unchanged:
  - search_agent()     → Tavily web search (unchanged)
  - process_content()  → Reader agent  (Gemini)
  - generate_report()  → Writer agent  (Gemini)
  - All return shapes identical to original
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

GEMINI_MODEL      = "gemini-2.5-pro"
TEMPERATURE       = 0.2


# ─── OUTPUT SCHEMAS ───────────────────────────────────────────────────────────

class ReaderOutput(BaseModel):
    summary:    str        = Field(description="Clean summarized research content")
    key_points: List[str]  = Field(description="Important extracted points")


class WriterOutput(BaseModel):
    title:        str       = Field(description="Research report title")
    introduction: str       = Field(description="Introduction section")
    key_findings: List[str] = Field(description="Key findings list")
    analysis:     str       = Field(description="Detailed analysis")
    conclusion:   str       = Field(description="Final conclusion")
    sources:      List[str] = Field(description="Source references")


# ─── SAFE JSON PARSER ─────────────────────────────────────────────────────────

def _safe_parse_json(text: str, defaults: dict) -> dict:
    """Extract a JSON object from LLM text with multiple fallback strategies."""
    # Strategy 1 — strip ```json … ``` fences
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except Exception:
            pass

    # Strategy 2 — find outermost { … }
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
    "title": "Research Report",
    "introduction": "",
    "key_findings": [],
    "analysis": "",
    "conclusion": "",
    "sources": [],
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
You are a professional research report writer.

Use ONLY the verified research information provided below.

RULES:
- Do NOT use external knowledge
- Do NOT hallucinate or invent statistics / claims
- If data is insufficient, explicitly say so
- Keep the report factual, concise, and readable
- Cite sources clearly

VERIFIED RESEARCH DATA:
{data}

SOURCE URLS:
{sources}

Return ONLY a valid JSON object — no markdown, no extra text — in exactly \
this structure:
{{
    "title": "<descriptive report title>",
    "introduction": "<introductory paragraph>",
    "key_findings": [
        "<finding 1>",
        "<finding 2>",
        "<finding 3>"
    ],
    "analysis": "<detailed analytical paragraph>",
    "conclusion": "<concluding paragraph>",
    "sources": ["<url 1>", "<url 2>"]
}}
"""

reader_prompt = PromptTemplate.from_template(_READER_TEMPLATE)
writer_prompt = PromptTemplate.from_template(_WRITER_TEMPLATE)


# ─── LAZY LLM + CHAIN FACTORY ─────────────────────────────────────────────────
# ChatGoogleGenerativeAI is created on first use, never at import time.
# A missing GOOGLE_API_KEY will NOT crash the module on startup.

_reader_chain = None
_writer_chain = None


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
        llm = _make_llm(max_output_tokens=2048)
        _reader_chain = reader_prompt | llm | StrOutputParser()
    return _reader_chain


def _get_writer_chain():
    global _writer_chain
    if _writer_chain is None:
        llm = _make_llm(max_output_tokens=4096)
        _writer_chain = writer_prompt | llm | StrOutputParser()
    return _writer_chain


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
    text = text[:MAX_SOURCE_LENGTH]
    chunks = [text[i: i + chunk_size] for i in range(0, len(text), chunk_size)]
    return chunks[:MAX_CHUNKS]


# ─── PROCESS CONTENT (Reader Agent) ──────────────────────────────────────────

def process_content(content: str) -> list:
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
            processed_chunks.append({
                "summary":    parsed.get("summary", ""),
                "key_points": parsed.get("key_points", []),
            })
        except Exception as exc:
            logger.error("Chunk %d failed: %s", idx + 1, exc)

    logger.warning("Reader processing completed")
    return processed_chunks


# ─── GENERATE REPORT (Writer Agent) ──────────────────────────────────────────

def generate_report(processed_data: str, sources) -> dict:
    logger.warning("Writer Agent started")

    if not processed_data:
        return {
            "title": "No Report",
            "introduction": "Insufficient data",
            "key_findings": [],
            "analysis": "No usable information found.",
            "conclusion": "Unable to generate report.",
            "sources": list(sources) if sources else [],
        }

    try:
        compact_data    = str(processed_data)[:4000]
        compact_sources = list(sources)[:3] if sources else []

        raw    = _get_writer_chain().invoke({
            "data":    compact_data,
            "sources": str(compact_sources),
        })
        parsed = _safe_parse_json(raw, _WRITER_DEFAULTS.copy())

        if not parsed.get("sources"):
            parsed["sources"] = compact_sources

        logger.warning("Writer Agent completed")
        return parsed

    except Exception as exc:
        logger.error("Report generation failed: %s", exc)
        return {
            "title": "Generation Failed",
            "introduction": "",
            "key_findings": [],
            "analysis": str(exc),
            "conclusion": "",
            "sources": list(sources) if sources else [],
        }


# ─── SELF-TEST ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = search_agent("Latest AI trends in 2026")
    print("\nSEARCH RESULTS:\n", results)
    if results.get("status") == "success" and results.get("results"):
        print("\nAGENTS READY FOR PIPELINE\n")
