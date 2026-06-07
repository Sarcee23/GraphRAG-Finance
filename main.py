"""
main.py  —  pipeline runner.

Usage:
  python main.py --phase 1 --ticker NVDA   # ingest + NER + graph seed
  python main.py --phase 2 --ticker NVDA   # embed into ChromaDB
  python main.py --phase 2 --all           # embed all tickers
"""

import argparse

from ingest.sec_scraper import SECScraper, run_all as ingest_all
from nlp.entity_extractor import EntityExtractor, process_ticker, run_all as ner_all
from graph.schema import GraphBuilder
from vector.embedder import ChunkEmbedder
from config import cfg


def phase1(ticker: str = None):
    print("\n" + "="*60)
    print("PHASE 1: Data Ingestion Pipeline")
    print("="*60)

    print("\n[1/3] Downloading SEC filings...")
    if ticker:
        SECScraper(ticker, cfg.TARGET_COMPANIES[ticker]).run()
    else:
        ingest_all()

    print("\n[2/3] Extracting entities (NER)...")
    extractor = EntityExtractor()
    if ticker:
        process_ticker(ticker, extractor)
    else:
        ner_all(extractor)

    print("\n[3/3] Building knowledge graph...")
    gb = GraphBuilder()
    gb.create_constraints()
    gb.seed_known_graph()

    print("\n[1/3] Verifying graph...")
    for row in gb.get_company_risks("NVDA"):
        print("  NVIDIA risks:", row)
    gb.close()

    print("\nPhase 1 complete.")
    print("Next: python main.py --phase 2 --ticker NVDA")


def phase2(ticker: str = None):
    print("\n" + "="*60)
    print("PHASE 2: Vector Embeddings")
    print("="*60)

    embedder = ChunkEmbedder()

    if ticker:
        embedder.embed_ticker(ticker)
        # Auto-run a test search so you can see it working immediately
        embedder.test_search(
            "NVIDIA supply chain risk Taiwan semiconductor",
            ticker=ticker
        )
    else:
        embedder.embed_all()
        embedder.test_search("supply chain risk Taiwan")

    print("\nPhase 2 complete.")
    print("Next: python main.py --phase 3 --ticker NVDA")


def phase3(ticker: str = None):
    from retrieval.hybrid import HybridRetriever
    print("\n" + "="*60)
    print("PHASE 3: Hybrid Retrieval Test")
    print("="*60)

    query = "How is NVIDIA exposed to supply chain risks through Taiwan?"
    retriever = HybridRetriever()
    context   = retriever.retrieve(query, top_k=5)

    print("\nGRAPH PATHS:")
    for p in context.graph_paths:
        print(" → ".join(p.nodes))
        for r in p.risk_descriptions:
            print(f"   Risk: {r}")

    print("\nTOP CHUNKS (re-ranked):")
    for i, c in enumerate(context.chunks, 1):
        print(f"[{i}] {c.ticker} {c.form_type} ({c.date}) | final={c.final_score}")
        print(f"     {c.text[:150]}...")

    print("\nPhase 3 complete.")
    print("Next: python main.py --phase 4")
    retriever.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GraphRAG Finance Pipeline")
    parser.add_argument("--phase",  type=int, help="1, 2, 3, or 4")
    parser.add_argument("--ticker", help="e.g. NVDA")
    parser.add_argument("--all",    action="store_true")
    args = parser.parse_args()

    t = args.ticker.upper() if args.ticker else None

    if args.phase == 1:
        phase1(ticker=t)
    elif args.phase == 3:
        phase3(ticker=t)
    elif args.phase == 2:
        if args.all:
            phase2(ticker=None)
        else:
            phase2(ticker=t)
    else:
        parser.print_help()

