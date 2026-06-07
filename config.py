"""
config.py  —  single source of truth for all settings.
Load with: from config import cfg
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Config:
    # ── Neo4j ────────────────────────────────────────────────
    NEO4J_URI      = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
    NEO4J_USER     = os.getenv("NEO4J_USER",     "neo4j")
    NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

    # ── Ollama ───────────────────────────────────────────────
    OLLAMA_HOST  = os.getenv("OLLAMA_HOST",  "http://localhost:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")

    # ── SEC EDGAR ────────────────────────────────────────────
    SEC_USER_AGENT    = os.getenv("SEC_USER_AGENT", "GraphRAG-Finance dev@example.com")
    SEC_BASE_URL      = "https://data.sec.gov"
    SEC_HEADERS       = {"User-Agent": SEC_USER_AGENT}

    # ── ChromaDB ─────────────────────────────────────────────
    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")
    CHROMA_COLLECTION  = "financial_docs"

    # ── Embeddings ───────────────────────────────────────────
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # fast, free, good enough

    # ── Data paths ───────────────────────────────────────────
    DATA_DIR      = Path("./data")
    RAW_DIR       = DATA_DIR / "raw"
    PROCESSED_DIR = DATA_DIR / "processed"

    # ── Target companies (expand this list freely) ───────────
    # Format: {ticker: CIK number from SEC EDGAR}
    TARGET_COMPANIES = {
        "NVDA":  "0001045810",
        "AAPL":  "0000320193",
        "MSFT":  "0000789019",
        "TSM":   "0001046179",   # TSMC
        "ASML":  "0000937556",
    }

    # ── Ingestion settings ───────────────────────────────────
    MAX_FILINGS_PER_COMPANY = 4   # last 4 10-K / 10-Q filings
    CHUNK_SIZE    = 512           # tokens per vector chunk
    CHUNK_OVERLAP = 64


cfg = Config()