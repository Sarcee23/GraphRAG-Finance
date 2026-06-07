"""
ingest/sec_scraper.py  —  Phase 1: pull SEC filings from EDGAR (free, no API key).

What it does:
  1. Fetches the company's filing history from SEC's submissions API
  2. Filters for 10-K (annual) and 10-Q (quarterly) filings
  3. Downloads the full text of each filing
  4. Chunks the text and saves to data/raw/<ticker>/

Usage:
  python -m ingest.sec_scraper --ticker NVDA
  python -m ingest.sec_scraper --all         # all companies in config
"""

import re
import time
import json
import argparse
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from config import cfg


# ── Helpers ──────────────────────────────────────────────────────────────────

def _get(url: str, retries: int = 3) -> requests.Response:
    """GET with retries and SEC rate-limit compliance (10 req/sec max)."""
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=cfg.SEC_HEADERS, timeout=15)
            resp.raise_for_status()
            time.sleep(0.12)   # stay under SEC's 10 req/sec limit
            return resp
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)   # exponential backoff


def _clean_text(html: str) -> str:
    """Strip HTML tags and normalise whitespace from a filing."""
    soup = BeautifulSoup(html, "lxml")
    # Remove boilerplate elements
    for tag in soup(["script", "style", "table"]):
        tag.decompose()
    text = soup.get_text(separator=" ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _chunk_text(text: str, chunk_size: int = cfg.CHUNK_SIZE,
                overlap: int = cfg.CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping word-level chunks.
    chunk_size and overlap are in words, not tokens — close enough for our purposes.
    """
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


# ── Main scraper ─────────────────────────────────────────────────────────────

class SECScraper:
    def __init__(self, ticker: str, cik: str):
        self.ticker = ticker.upper()
        self.cik    = cik.lstrip("0")          # SEC API uses zero-padded 10-digit CIK
        self.cik_padded = cik.zfill(10)
        self.out_dir = cfg.RAW_DIR / self.ticker
        self.out_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: get list of filings ───────────────────────────────────────

    def get_filing_list(self, form_types: list[str] = ["10-K", "10-Q"]) -> list[dict]:
        """
        Fetch the company's filing history from SEC submissions API.
        Returns a list of dicts: {accession, form_type, date, primary_doc}.
        """
        url = f"{cfg.SEC_BASE_URL}/submissions/CIK{self.cik_padded}.json"
        print(f"  Fetching filing list for {self.ticker} (CIK {self.cik_padded})...")

        data = _get(url).json()
        recent = data.get("filings", {}).get("recent", {})

        # The API returns parallel arrays — zip them together
        filings = []
        for i, form in enumerate(recent.get("form", [])):
            if form not in form_types:
                continue
            filings.append({
                "ticker":       self.ticker,
                "form_type":    form,
                "date":         recent["filingDate"][i],
                "accession":    recent["accessionNumber"][i].replace("-", ""),
                "primary_doc":  recent["primaryDocument"][i],
            })

        # Sort newest first, cap at MAX_FILINGS_PER_COMPANY
        filings.sort(key=lambda x: x["date"], reverse=True)
        return filings[: cfg.MAX_FILINGS_PER_COMPANY]

    # ── Step 2: download a single filing ─────────────────────────────────

    def download_filing(self, filing: dict) -> str | None:
        """
        Download the primary document for a filing.
        Returns the cleaned plain text, or None on failure.
        """
        acc     = filing["accession"]
        doc     = filing["primary_doc"]
        cik_raw = self.cik

        url = (
            f"https://www.sec.gov/Archives/edgar/data/"
            f"{cik_raw}/{acc}/{doc}"
        )
        try:
            resp = _get(url)
            return _clean_text(resp.text)
        except Exception as e:
            print(f"    Warning: could not download {url}: {e}")
            return None

    # ── Step 3: save chunks to disk ───────────────────────────────────────

    def save_chunks(self, filing: dict, text: str) -> list[dict]:
        """
        Chunk the text and save to JSONL.
        Returns list of chunk dicts (used later for embedding).
        """
        chunks = _chunk_text(text)
        out_path = self.out_dir / f"{filing['form_type']}_{filing['date']}.jsonl"

        records = []
        with open(out_path, "w", encoding="utf-8") as f:
            for idx, chunk in enumerate(chunks):
                record = {
                    "ticker":    self.ticker,
                    "form_type": filing["form_type"],
                    "date":      filing["date"],
                    "chunk_idx": idx,
                    "text":      chunk,
                    # Metadata used later for ChromaDB filtering
                    "source":    f"{self.ticker} {filing['form_type']} {filing['date']} chunk {idx}",
                }
                f.write(json.dumps(record) + "\n")
                records.append(record)

        print(f"    Saved {len(chunks)} chunks → {out_path}")
        return records

    # ── Orchestrate all three steps ───────────────────────────────────────

    def run(self) -> list[dict]:
        """Run the full ingestion pipeline for this ticker. Returns all chunk records."""
        print(f"\n{'='*50}")
        print(f"Ingesting {self.ticker}")
        print(f"{'='*50}")

        filings = self.get_filing_list()
        print(f"  Found {len(filings)} relevant filings")

        all_chunks = []
        for filing in tqdm(filings, desc=f"  Downloading {self.ticker}"):
            text = self.download_filing(filing)
            if not text:
                continue
            chunks = self.save_chunks(filing, text)
            all_chunks.extend(chunks)

        print(f"  Total chunks: {len(all_chunks)}")
        return all_chunks


# ── Entry point ───────────────────────────────────────────────────────────────

def run_all() -> None:
    """Ingest all companies defined in config."""
    all_chunks = []
    for ticker, cik in cfg.TARGET_COMPANIES.items():
        scraper = SECScraper(ticker, cik)
        chunks  = scraper.run()
        all_chunks.extend(chunks)

    # Save a manifest so downstream steps know what was ingested
    manifest_path = cfg.RAW_DIR / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump({"total_chunks": len(all_chunks),
                   "companies": list(cfg.TARGET_COMPANIES.keys())}, f, indent=2)
    print(f"\nDone. {len(all_chunks)} total chunks. Manifest: {manifest_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", help="Single ticker, e.g. NVDA")
    parser.add_argument("--all",    action="store_true", help="Ingest all companies in config")
    args = parser.parse_args()

    if args.all:
        run_all()
    elif args.ticker:
        t = args.ticker.upper()
        if t not in cfg.TARGET_COMPANIES:
            print(f"Unknown ticker '{t}'. Add it to cfg.TARGET_COMPANIES first.")
        else:
            SECScraper(t, cfg.TARGET_COMPANIES[t]).run()
    else:
        parser.print_help()