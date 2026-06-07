"""
nlp/entity_extractor.py  —  Phase 1b: extract entities from ingested chunks.

Runs spaCy NER on every chunk and extracts:
  - Companies (ORG)
  - People / executives (PERSON)
  - Geographies (GPE, LOC)
  - Risk terms (custom rule-based matcher)
  - Money / percentages (for context)

Output goes to data/processed/<ticker>_entities.jsonl

Usage:
  python -m nlp.entity_extractor --ticker NVDA
  python -m nlp.entity_extractor --all
"""

import json
import argparse
from pathlib import Path

import spacy
from spacy.matcher import PhraseMatcher
from tqdm import tqdm

from config import cfg


# ── Risk vocabulary ───────────────────────────────────────────────────────────
# These are the phrases we flag as risk signals in financial text.
# Expand this list aggressively — it drives edge creation in the knowledge graph.

RISK_TERMS = [
    # Supply chain
    "supply chain", "supply-chain", "single supplier", "supplier concentration",
    "manufacturing risk", "fab capacity", "chip shortage", "semiconductor shortage",
    "lead time", "packaging bottleneck", "CoWoS", "advanced packaging",

    # Geopolitical
    "geopolitical", "geopolitical risk", "Taiwan Strait", "trade restriction",
    "export control", "export restriction", "trade war", "sanctions",
    "US-China", "China-Taiwan", "military conflict", "national security",

    # Financial
    "revenue concentration", "customer concentration", "single customer",
    "liquidity risk", "credit risk", "interest rate risk",

    # Operational
    "natural disaster", "earthquake", "power outage", "cyber attack",
    "data breach", "regulatory risk", "compliance risk",
]

FINANCIAL_RELATIONSHIPS = [
    "supplies", "manufactures", "acquires", "partners with", "competes with",
    "joint venture", "licensing agreement", "supply agreement", "foundry agreement",
]


# ── Extractor class ───────────────────────────────────────────────────────────

class EntityExtractor:
    def __init__(self):
        print("Loading spaCy model...")
        # en_core_web_sm is fast; swap for en_core_web_trf for higher accuracy
        self.nlp = spacy.load("en_core_web_sm")
        self._build_risk_matcher()

    def _build_risk_matcher(self):
        """Add a PhraseMatcher for financial risk terms spaCy's NER won't catch."""
        self.risk_matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        patterns = list(self.nlp.pipe(RISK_TERMS))
        self.risk_matcher.add("RISK_TERM", patterns)

        self.rel_matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        rel_patterns = list(self.nlp.pipe(FINANCIAL_RELATIONSHIPS))
        self.rel_matcher.add("RELATIONSHIP", rel_patterns)

    def extract(self, text: str) -> dict:
        """
        Run NER + rule-based matching on a text chunk.
        Returns a dict of extracted entity lists.
        """
        doc = self.nlp(text[:100_000])   # spaCy has a default length limit

        # Standard NER
        companies  = list({e.text for e in doc.ents if e.label_ == "ORG"})
        people     = list({e.text for e in doc.ents if e.label_ == "PERSON"})
        geos       = list({e.text for e in doc.ents
                           if e.label_ in ("GPE", "LOC", "FAC")})
        money      = list({e.text for e in doc.ents
                           if e.label_ in ("MONEY", "PERCENT")})

        # Custom risk terms
        risk_matches = self.risk_matcher(doc)
        risks = list({doc[s:e].text.lower() for _, s, e in risk_matches})

        # Custom relationship terms
        rel_matches = self.rel_matcher(doc)
        relationships = list({doc[s:e].text.lower() for _, s, e in rel_matches})

        return {
            "companies":     companies,
            "people":        people,
            "geographies":   geos,
            "money":         money,
            "risk_terms":    risks,
            "relationships": relationships,
        }


# ── Process a ticker's chunks ─────────────────────────────────────────────────

def process_ticker(ticker: str, extractor: EntityExtractor) -> list[dict]:
    raw_dir    = cfg.RAW_DIR / ticker
    out_dir    = cfg.PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path   = out_dir / f"{ticker}_entities.jsonl"

    jsonl_files = list(raw_dir.glob("*.jsonl"))
    if not jsonl_files:
        print(f"No raw chunks found for {ticker}. Run sec_scraper first.")
        return []

    records = []
    with open(out_path, "w", encoding="utf-8") as out_f:
        for jsonl_file in jsonl_files:
            chunks = [json.loads(l) for l in jsonl_file.read_text().splitlines() if l]
            for chunk in tqdm(chunks, desc=f"  NER {ticker}/{jsonl_file.name}"):
                entities = extractor.extract(chunk["text"])
                record = {**chunk, "entities": entities}
                out_f.write(json.dumps(record) + "\n")
                records.append(record)

    print(f"  Saved {len(records)} annotated chunks → {out_path}")
    return records


def run_all(extractor: EntityExtractor) -> None:
    for ticker in cfg.TARGET_COMPANIES:
        process_ticker(ticker, extractor)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", help="e.g. NVDA")
    parser.add_argument("--all",    action="store_true")
    args = parser.parse_args()

    extractor = EntityExtractor()

    if args.all:
        run_all(extractor)
    elif args.ticker:
        process_ticker(args.ticker.upper(), extractor)
    else:
        parser.print_help()