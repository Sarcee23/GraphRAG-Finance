"""
vector/embedder.py  —  Phase 2: embed chunks into ChromaDB.

Reads every annotated chunk from data/processed/<ticker>_entities.jsonl,
generates a vector embedding with sentence-transformers, and stores it in
ChromaDB alongside its metadata (ticker, form_type, date, source).

After this runs you can do semantic search like:
  "What did NVIDIA say about Taiwan supply chain risk?"
and get back the most relevant chunks with sources.

Usage:
  python -m vector.embedder --ticker NVDA
  python -m vector.embedder --all
"""

import json
import argparse
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import cfg


def get_chroma_collection():
    """Return (client, collection) — creates collection if it doesn't exist."""
    client = chromadb.PersistentClient(
        path=str(cfg.CHROMA_PERSIST_DIR),
        settings=Settings(anonymized_telemetry=False)
    )
    collection = client.get_or_create_collection(
        name=cfg.CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"}   # cosine similarity
    )
    return client, collection


class ChunkEmbedder:
    def __init__(self):
        print(f"Loading embedding model: {cfg.EMBEDDING_MODEL}")
        self.model      = SentenceTransformer(cfg.EMBEDDING_MODEL)
        _, self.collection = get_chroma_collection()
        print(f"ChromaDB collection '{cfg.CHROMA_COLLECTION}' ready.")

    def embed_ticker(self, ticker: str) -> int:
        """Embed all chunks for one ticker. Returns number of chunks added."""
        jsonl_path = cfg.PROCESSED_DIR / f"{ticker}_entities.jsonl"
        if not jsonl_path.exists():
            print(f"  No processed file for {ticker}. Run entity_extractor first.")
            return 0

        # Load all chunks
        chunks = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        print(f"\n  Embedding {len(chunks)} chunks for {ticker}...")

        # Process in batches of 64 for speed
        BATCH = 64
        total_added = 0

        for i in tqdm(range(0, len(chunks), BATCH), desc=f"  {ticker}"):
            batch = chunks[i : i + BATCH]

            texts = [c["text"] for c in batch]
            ids   = [f"{c['ticker']}_{c['form_type']}_{c['date']}_{c['chunk_idx']}"
                     for c in batch]

            # Build metadata dicts — ChromaDB only accepts str/int/float/bool values
            metadatas = []
            for c in batch:
                ents = c.get("entities", {})
                metadatas.append({
                    "ticker":      c["ticker"],
                    "form_type":   c["form_type"],
                    "date":        c["date"],
                    "chunk_idx":   int(c["chunk_idx"]),
                    "source":      c.get("source", ""),
                    # Flatten entity lists into comma-separated strings for filtering
                    "companies":   ", ".join(ents.get("companies",   [])[:10]),
                    "geographies": ", ".join(ents.get("geographies", [])[:10]),
                    "risk_terms":  ", ".join(ents.get("risk_terms",  [])[:10]),
                })

            # Generate embeddings
            embeddings = self.model.encode(
                texts,
                batch_size=32,
                show_progress_bar=False,
                normalize_embeddings=True   # for cosine similarity
            ).tolist()

            # Upsert into ChromaDB (safe to re-run — skips existing IDs)
            self.collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            total_added += len(batch)

        print(f"  Done. {total_added} chunks embedded for {ticker}.")
        print(f"  Collection total: {self.collection.count()} documents.")
        return total_added

    def embed_all(self) -> None:
        """Embed all tickers defined in config."""
        grand_total = 0
        for ticker in cfg.TARGET_COMPANIES:
            grand_total += self.embed_ticker(ticker)
        print(f"\nAll done. {grand_total} chunks total in ChromaDB.")

    def test_search(self, query: str, ticker: str = None, n: int = 3) -> None:
        """Quick sanity-check search — run this after embedding to verify."""
        print(f"\nTest search: '{query}'")
        query_vec = self.model.encode(query, normalize_embeddings=True).tolist()

        where = {"ticker": ticker} if ticker else None

        results = self.collection.query(
            query_embeddings=[query_vec],
            n_results=n,
            where=where,
            include=["documents", "metadatas", "distances"]
        )

        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        )):
            score = round(1 - dist, 3)   # convert distance to similarity
            print(f"\n  [{i+1}] Score: {score}  |  {meta['ticker']} {meta['form_type']} {meta['date']}")
            print(f"       {doc[:200]}...")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", help="Embed one ticker, e.g. NVDA")
    parser.add_argument("--all",    action="store_true", help="Embed all tickers")
    parser.add_argument("--test",   help="Run a test query after embedding")
    args = parser.parse_args()

    embedder = ChunkEmbedder()

    if args.all:
        embedder.embed_all()
    elif args.ticker:
        embedder.embed_ticker(args.ticker.upper())
    else:
        parser.print_help()
        raise SystemExit

    if args.test:
        embedder.test_search(args.test, ticker=args.ticker.upper() if args.ticker else None)