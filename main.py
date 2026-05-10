# ============================================================
# main.py — FastAPI entry point
#
# IMPORT ORDER IS CRITICAL:
#   1. stdlib
#   2. dotenv load  ← must happen before any local module import
#   3. third-party (fastapi, pydantic, …)
#   4. local modules (pipeline, agents, tools)
#
# This ensures os.getenv() works correctly in every module
# that reads env vars at import time, including under
# uvicorn --reload and Render's gunicorn worker restarts.
# ============================================================

import os
import logging
from pathlib import Path

from dotenv import load_dotenv

# ------------------------------------------------------------------
# Load .env relative to THIS file — safe regardless of working dir,
# uvicorn --reload, or Render deployment CWD.
# override=False means real environment variables always win
# (Render injects them directly; .env is only for local dev).
# ------------------------------------------------------------------
_ENV_PATH = Path(__file__).parent / ".env"
_LOADED   = load_dotenv(dotenv_path=_ENV_PATH, override=False)

# ------------------------------------------------------------------
# Startup debug — visible in Render logs and local uvicorn output.
# Redacts key values; only confirms presence.
# ------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
_log = logging.getLogger("main")
_log.info(".env path    : %s", _ENV_PATH)
_log.info(".env exists  : %s", _ENV_PATH.exists())
_log.info(".env loaded  : %s", _LOADED)
_log.info("TAVILY_API_KEY present : %s", bool(os.getenv("TAVILY_API_KEY")))
_log.info("GROQ_API_KEY   present : %s", bool(os.getenv("GROQ_API_KEY")))
_log.info("GOOGLE_API_KEY present : %s", bool(os.getenv("GOOGLE_API_KEY")))

# ------------------------------------------------------------------
# Third-party imports (after dotenv is loaded)
# ------------------------------------------------------------------
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ------------------------------------------------------------------
# Local imports (after dotenv is loaded — env vars are now set)
# ------------------------------------------------------------------
from pipeline import run_research_pipeline  # noqa: E402

# ------------------------------------------------------------------
# App
# ------------------------------------------------------------------
app = FastAPI(title="GENAI Research API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


@app.get("/")
async def root():
    return {"status": "Backend Running"}


@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        result = run_research_pipeline(req.message)
        return {"success": True, "result": result}
    except Exception as exc:
        _log.exception("Pipeline error for query=%r", req.message)
        raise HTTPException(status_code=500, detail=str(exc))
