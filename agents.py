"""
agents.py — Reader and Writer agent chains
Fixed:
  - Lazy LLM + chain initialisation: ChatGroq is never called at import time,
    so a missing GROQ_API_KEY does NOT crash the module and the pipeline loads.
  - `list[str]` → `List[str]` (typing module): works on Python 3.8 – 3.12.
  - Prompt templates use explicit JSON format descriptions with escaped braces
    instead of JsonOutputParser.get_format_instructions(), avoiding any
    Python str.format() conflicts with JSON schema curly-braces.
  - JsonOutputParser used without pydantic_object for lenient parsing; a
    separate safe_json_parse() fallback handles malformed LLM output so small
    models (llama-3.1-8b-instant) don't cause chain crashes.
  - All public function signatures and return shapes are identical to the
    original so pipeline.py works without changes.
"""

from dotenv import load_dotenv
import os
import logging
import json
import re

from typing import List, Optional

from functools import lru_cache

from langchain_groq import ChatGroq

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser

from pydantic import BaseModel, Field

from tools import web_search


# ---------------------------------
# ENV + LOGGING
# ---------------------------------

load_dotenv()

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ---------------------------------
# CONFIG
# ---------------------------------

MAX_RESULTS = 3

CHUNK_SIZE = 2000

MAX_CHUNKS = 3

MAX_SOURCE_LENGTH = 6000


# ---------------------------------
# OUTPUT SCHEMAS (typing only)
# List[str] used instead of list[str] for Python 3.8 compat
# ---------------------------------

class ReaderOutput(BaseModel):

    summary: str = Field(
        description="Clean summarized research content"
    )

    key_points: List[str] = Field(
        description="Important extracted points"
    )


class WriterOutput(BaseModel):

    title: str = Field(
        description="Research report title"
    )

    introduction: str = Field(
        description="Introduction section"
    )

    key_findings: List[str] = Field(
        description="Key findings list"
    )

    analysis: str = Field(
        description="Detailed analysis"
    )

    conclusion: str = Field(
        description="Final conclusion"
    )

    sources: List[str] = Field(
        description="Source references"
    )


# ---------------------------------
# SAFE JSON PARSER
# Handles markdown fences, partial JSON, and missing keys gracefully.
# Used as a fallback when JsonOutputParser raises.
# ---------------------------------

def _safe_parse_json(text: str, defaults: dict) -> dict:
    """
    Extract a JSON object from `text` with multiple fallback strategies.
    Returns `defaults` if nothing valid can be parsed.
    """

    # Strategy 1 – strip ```json ... ``` fences
    fence = re.search(
        r"```(?:json)?\s*([\s\S]*?)```",
        text,
        re.IGNORECASE
    )
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except Exception:
            pass

    # Strategy 2 – find outermost { ... }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start: end + 1])
        except Exception:
            pass

    # Strategy 3 – return defaults
    logger.warning("JSON parse fallback: returning defaults")
    return defaults


_READER_DEFAULTS = {
    "summary": "",
    "key_points": []
}

_WRITER_DEFAULTS = {
    "title": "Research Report",
    "introduction": "",
    "key_findings": [],
    "analysis": "",
    "conclusion": "",
    "sources": []
}


# ---------------------------------
# PROMPT TEMPLATES
# Braces inside the description blocks are escaped ({{ / }}) so
# PromptTemplate.from_template() does not mistake them for variables.
# ---------------------------------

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


# ---------------------------------
# LAZY LLM + CHAIN FACTORY
# ChatGroq is created on first use, not at import time.
# This prevents a missing GROQ_API_KEY from crashing the module.
# ---------------------------------

_reader_chain = None
_writer_chain = None


def _make_llm(max_tokens: int = 1800) -> ChatGroq:
    """Create a ChatGroq instance. Raises RuntimeError with a clear message
    if GROQ_API_KEY is absent."""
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
        max_tokens=max_tokens,
    )


def _get_reader_chain():
    global _reader_chain
    if _reader_chain is None:
        llm = _make_llm(max_tokens=1800)
        _reader_chain = reader_prompt | llm | StrOutputParser()
    return _reader_chain


def _get_writer_chain():
    global _writer_chain
    if _writer_chain is None:
        llm = _make_llm(max_tokens=1800)
        _writer_chain = writer_prompt | llm | StrOutputParser()
    return _writer_chain


# ---------------------------------
# SEARCH CACHE
# ---------------------------------

@lru_cache(maxsize=32)
def cached_search(
    query,
    max_results
):

    return web_search(
        query,
        max_results=max_results
    )


# ---------------------------------
# SEARCH AGENT
# ---------------------------------

def search_agent(
    query,
    max_results=MAX_RESULTS
):

    logger.warning(
        f"Search started: {query}"
    )

    enhanced_query = (
        f"{query} research overview"
    )

    results = cached_search(
        enhanced_query,
        max_results
    )

    logger.warning(
        "Search completed"
    )

    return results


# ---------------------------------
# CHUNKING
# ---------------------------------

def chunk_text(
    text,
    chunk_size=CHUNK_SIZE
):

    if not text:
        return []

    text = text[:MAX_SOURCE_LENGTH]

    chunks = []

    for i in range(
        0,
        len(text),
        chunk_size
    ):

        chunks.append(
            text[i:i + chunk_size]
        )

    return chunks[:MAX_CHUNKS]


# ---------------------------------
# PROCESS CONTENT  (Reader Agent)
# ---------------------------------

def process_content(content):

    logger.warning(
        "Reader processing started"
    )

    chunks = chunk_text(content)

    if not chunks:
        return []

    processed_chunks = []

    for index, chunk in enumerate(chunks):

        logger.warning(
            f"Chunk {index + 1}/{len(chunks)}"
        )

        try:

            raw = _get_reader_chain().invoke(
                {"content": chunk}
            )

            parsed = _safe_parse_json(
                raw,
                _READER_DEFAULTS.copy()
            )

            processed_chunks.append({
                "summary": parsed.get("summary", ""),
                "key_points": parsed.get("key_points", [])
            })

        except Exception as e:

            logger.error(
                f"Chunk {index + 1} failed: {str(e)}"
            )

    logger.warning(
        "Reader processing completed"
    )

    return processed_chunks


# ---------------------------------
# GENERATE REPORT  (Writer Agent)
# ---------------------------------

def generate_report(
    processed_data,
    sources
):

    logger.warning(
        "Writer Agent started"
    )

    if not processed_data:

        return {
            "title": "No Report",
            "introduction": "Insufficient data",
            "key_findings": [],
            "analysis": "No usable information found.",
            "conclusion": "Unable to generate report.",
            "sources": list(sources) if sources else []
        }

    try:

        compact_data = str(processed_data)[:4000]

        compact_sources = list(sources)[:3] if sources else []

        raw = _get_writer_chain().invoke({
            "data": compact_data,
            "sources": str(compact_sources)
        })

        parsed = _safe_parse_json(
            raw,
            _WRITER_DEFAULTS.copy()
        )

        # Ensure sources list is always present
        if not parsed.get("sources"):
            parsed["sources"] = compact_sources

        logger.warning(
            "Writer Agent completed"
        )

        return parsed

    except Exception as e:

        logger.error(
            f"Report generation failed: {str(e)}"
        )

        return {
            "title": "Generation Failed",
            "introduction": "",
            "key_findings": [],
            "analysis": str(e),
            "conclusion": "",
            "sources": list(sources) if sources else []
        }


# ---------------------------------
# TEST
# ---------------------------------

if __name__ == "__main__":

    query = "Latest AI trends in 2026"

    search_results = search_agent(query)

    print("\nSEARCH RESULTS:\n")

    print(search_results)

    if (
        search_results.get("status")
        == "success"
        and search_results.get("results")
    ):

        print(
            "\nAGENTS READY FOR PIPELINE\n"
        )