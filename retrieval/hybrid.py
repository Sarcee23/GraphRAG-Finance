"""
retrieval/hybrid.py  —  Phase 3: hybrid retrieval chain.

Given a natural language query, this module:
  1. Parses entities from the query (company, geography, risk terms)
  2. Traverses the Neo4j knowledge graph to find relationship paths
  3. Runs semantic search in ChromaDB for relevant text chunks
  4. Re-ranks chunks using graph entity overlap scoring
  5. Returns a structured context object ready for the LLM prompt

Usage:
  python -m retrieval.hybrid --query "How is NVIDIA exposed to supply chain risks through Taiwan?"
"""

import re
import argparse
from dataclasses import dataclass, field

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase

from config import cfg


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class GraphPath:
    """One traversal path returned from Neo4j."""
    nodes: list[str]
    relationships: list[str]
    risk_descriptions: list[str]

    def to_text(self) -> str:
        """Serialise to plain text for the LLM prompt."""
        path_str = " → ".join(self.nodes)
        risks = "; ".join(self.risk_descriptions) if self.risk_descriptions else "none identified"
        return f"Path: {path_str}\nRisks: {risks}"


@dataclass
class RetrievedChunk:
    """One text chunk from ChromaDB with its scores."""
    text: str
    source: str
    ticker: str
    form_type: str
    date: str
    semantic_score: float
    graph_boost: float = 0.0
    final_score: float = 0.0


@dataclass
class HybridContext:
    """Everything the LLM needs to generate a grounded answer."""
    query: str
    entities: dict
    graph_paths: list[GraphPath]
    chunks: list[RetrievedChunk]

    def build_prompt(self) -> str:
        """Assemble the full prompt string for the LLM."""
        lines = []

        # Section 1: graph facts
        lines.append("### KNOWLEDGE GRAPH CONTEXT ###")
        if self.graph_paths:
            for p in self.graph_paths:
                lines.append(p.to_text())
        else:
            lines.append("No direct graph paths found for these entities.")

        lines.append("")

        # Section 2: text evidence with citations
        lines.append("### RETRIEVED EVIDENCE ###")
        for i, chunk in enumerate(self.chunks, 1):
            lines.append(f"[{i}] Source: {chunk.ticker} {chunk.form_type} ({chunk.date})")
            lines.append(chunk.text[:600])
            lines.append("")

        # Section 3: instructions
        lines.append("### INSTRUCTIONS ###")
        lines.append(f"Question: {self.query}")
        lines.append("")
        lines.append(
            "Using ONLY the graph context and evidence above, answer the question. "
            "Cite each factual claim with [source number]. "
            "Structure your answer as: (1) Direct risks, (2) Indirect risks, "
            "(3) Any graph relationships not supported by the text evidence. "
            "Do not use any knowledge outside the provided context."
        )
        return "\n".join(lines)


# ── Entity parser ─────────────────────────────────────────────────────────────

# Map common company names/tickers to Neo4j ticker values
COMPANY_MAP = {
    "nvidia": "NVDA", "nvda": "NVDA",
    "apple": "AAPL",  "aapl": "AAPL",
    "microsoft": "MSFT", "msft": "MSFT",
    "tsmc": "TSM",    "tsm": "TSM",
    "asml": "ASML",
}

GEOGRAPHY_KEYWORDS = [
    "taiwan", "china", "usa", "united states", "netherlands",
    "japan", "south korea", "india", "europe",
]

RISK_KEYWORDS = [
    "supply chain", "supply-chain", "geopolitical", "export control",
    "sanctions", "shortage", "concentration", "single supplier",
    "earthquake", "typhoon", "natural disaster", "trade war",
    "manufacturing risk", "packaging", "fab capacity",
]


def parse_query_entities(query: str) -> dict:
    """
    Extract companies, geographies, and risk terms from a query string.
    Simple rule-based — good enough without needing spaCy at query time.
    """
    q_lower = query.lower()

    companies = [
        ticker for name, ticker in COMPANY_MAP.items()
        if name in q_lower
    ]
    # Deduplicate while preserving order
    companies = list(dict.fromkeys(companies))

    geographies = [geo for geo in GEOGRAPHY_KEYWORDS if geo in q_lower]

    risk_terms = [term for term in RISK_KEYWORDS if term in q_lower]

    return {
        "companies":   companies,
        "geographies": geographies,
        "risk_terms":  risk_terms,
    }


# ── Graph retriever ───────────────────────────────────────────────────────────

class GraphRetriever:
    def __init__(self):
        self.driver = GraphDatabase.driver(
            cfg.NEO4J_URI,
            auth=(cfg.NEO4J_USER, cfg.NEO4J_PASSWORD)
        )

    def close(self):
        self.driver.close()

    def _run(self, query: str, **params) -> list[dict]:
        with self.driver.session() as session:
            return session.run(query, **params).data()

    def get_supply_chain_risks(self, ticker: str,
                                target_geo: str = None) -> list[GraphPath]:
        """
        Traverse from a company through supply chain edges to geographies
        and their risk factors. Up to 3 hops deep.
        """
        cypher = """
        MATCH (c:Company {ticker: $ticker})
        OPTIONAL MATCH path1 = (c)-[:MANUFACTURES_VIA|SUPPLIES*1..2]->(supplier:Company)
                               -[:MANUFACTURES_IN|OPERATES_IN]->(geo:Geography)
        OPTIONAL MATCH path2 = (c)-[:MANUFACTURES_IN|OPERATES_IN]->(geo2:Geography)
        WITH c,
             collect(DISTINCT {
                 supplier: supplier.name,
                 geo: geo.name,
                 type: 'via_supplier'
             }) AS supplier_paths,
             collect(DISTINCT {
                 geo: geo2.name,
                 type: 'direct'
             }) AS direct_paths
        RETURN supplier_paths, direct_paths
        """
        rows = self._run(cypher, ticker=ticker)
        if not rows:
            return []

        paths = []
        row = rows[0]

        for sp in row.get("supplier_paths", []):
            if not sp.get("geo"):
                continue
            if target_geo and target_geo.lower() not in (sp["geo"] or "").lower():
                continue

            # Now get risks for this geography
            risks = self._get_geo_risks(sp["geo"])
            company_name = self._get_company_name(ticker)
            supplier_name = sp.get("supplier") or "unknown supplier"

            paths.append(GraphPath(
                nodes=[company_name, supplier_name, sp["geo"]],
                relationships=["MANUFACTURES_VIA", "MANUFACTURES_IN"],
                risk_descriptions=risks,
            ))

        for dp in row.get("direct_paths", []):
            if not dp.get("geo"):
                continue
            if target_geo and target_geo.lower() not in (dp["geo"] or "").lower():
                continue
            risks = self._get_geo_risks(dp["geo"])
            company_name = self._get_company_name(ticker)
            paths.append(GraphPath(
                nodes=[company_name, dp["geo"]],
                relationships=["OPERATES_IN"],
                risk_descriptions=risks,
            ))

        return paths

    def get_direct_risks(self, ticker: str) -> list[str]:
        """Get risk factors directly attached to a company node."""
        rows = self._run(
            """
            MATCH (c:Company {ticker: $ticker})-[:HAS_RISK]->(r:RiskFactor)
            RETURN r.description AS desc
            """,
            ticker=ticker
        )
        return [r["desc"] for r in rows if r.get("desc")]

    def _get_geo_risks(self, geo_name: str) -> list[str]:
        rows = self._run(
            """
            MATCH (g:Geography {name: $name})-[:HAS_RISK]->(r:RiskFactor)
            RETURN r.description AS desc
            """,
            name=geo_name
        )
        return [r["desc"] for r in rows if r.get("desc")]

    def _get_company_name(self, ticker: str) -> str:
        rows = self._run(
            "MATCH (c:Company {ticker: $ticker}) RETURN c.name AS name",
            ticker=ticker
        )
        return rows[0]["name"] if rows else ticker


# ── Semantic retriever ────────────────────────────────────────────────────────

class SemanticRetriever:
    def __init__(self):
        self.model = SentenceTransformer(cfg.EMBEDDING_MODEL)
        client = chromadb.PersistentClient(
            path=str(cfg.CHROMA_PERSIST_DIR),
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = client.get_collection(cfg.CHROMA_COLLECTION)

    def search(self, query: str, ticker: str = None,
               n: int = 8) -> list[RetrievedChunk]:
        """Return top-n semantically similar chunks, optionally filtered by ticker."""
        query_vec = self.model.encode(
            query, normalize_embeddings=True
        ).tolist()

        where = {"ticker": ticker} if ticker else None

        results = self.collection.query(
            query_embeddings=[query_vec],
            n_results=min(n, self.collection.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append(RetrievedChunk(
                text=doc,
                source=meta.get("source", ""),
                ticker=meta.get("ticker", ""),
                form_type=meta.get("form_type", ""),
                date=meta.get("date", ""),
                semantic_score=round(1 - dist, 4),
            ))

        return chunks


# ── Hybrid re-ranker ──────────────────────────────────────────────────────────

def entity_overlap_score(chunk: RetrievedChunk,
                          graph_paths: list[GraphPath],
                          geo_entities: list[str]) -> float:
    """
    Boost score if the chunk mentions entities that appeared in graph paths.
    Returns a float in [0, 1].
    """
    text_lower = chunk.text.lower()
    graph_entities = set()

    for path in graph_paths:
        for node in path.nodes:
            if node:
                graph_entities.add(node.lower())
        for risk in path.risk_descriptions:
            # Extract key words from risk descriptions
            for word in risk.lower().split():
                if len(word) > 4:
                    graph_entities.add(word)

    for geo in geo_entities:
        graph_entities.add(geo.lower())

    if not graph_entities:
        return 0.0

    matches = sum(1 for entity in graph_entities if entity in text_lower)
    return min(matches / max(len(graph_entities), 1), 1.0)


def rerank(chunks: list[RetrievedChunk],
           graph_paths: list[GraphPath],
           geo_entities: list[str],
           semantic_weight: float = 0.6,
           graph_weight: float = 0.4,
           top_k: int = 5) -> list[RetrievedChunk]:
    """
    Compute final scores and return top_k chunks.
    final_score = semantic_score * 0.6 + entity_overlap * 0.4
    """
    for chunk in chunks:
        boost = entity_overlap_score(chunk, graph_paths, geo_entities)
        chunk.graph_boost  = round(boost, 4)
        chunk.final_score  = round(
            chunk.semantic_score * semantic_weight + boost * graph_weight, 4
        )

    chunks.sort(key=lambda c: c.final_score, reverse=True)
    return chunks[:top_k]


# ── Main HybridRetriever ──────────────────────────────────────────────────────

class HybridRetriever:
    def __init__(self):
        print("Initialising hybrid retriever...")
        self.graph    = GraphRetriever()
        self.semantic = SemanticRetriever()
        print("Ready.")

    def close(self):
        self.graph.close()

    def retrieve(self, query: str, top_k: int = 5) -> HybridContext:
        """
        Full hybrid retrieval pipeline. Returns a HybridContext ready for generation.
        """
        # Step 1: parse entities from query
        entities = parse_query_entities(query)
        print(f"\nEntities: {entities}")

        # Step 2: graph traversal for each company found
        all_graph_paths = []
        for ticker in entities["companies"]:
            target_geo = entities["geographies"][0] if entities["geographies"] else None
            paths = self.graph.get_supply_chain_risks(ticker, target_geo=target_geo)
            all_graph_paths.extend(paths)

            direct_risks = self.graph.get_direct_risks(ticker)
            if direct_risks:
                all_graph_paths.append(GraphPath(
                    nodes=[ticker, "direct risk factors"],
                    relationships=["HAS_RISK"],
                    risk_descriptions=direct_risks,
                ))

        print(f"Graph paths found: {len(all_graph_paths)}")

        # Step 3: semantic search — use first company ticker as filter if available
        ticker_filter = entities["companies"][0] if entities["companies"] else None
        chunks = self.semantic.search(query, ticker=ticker_filter, n=8)
        print(f"Semantic chunks retrieved: {len(chunks)}")

        # Step 4: re-rank with graph boost
        ranked_chunks = rerank(
            chunks,
            graph_paths=all_graph_paths,
            geo_entities=entities["geographies"],
            top_k=top_k,
        )

        return HybridContext(
            query=query,
            entities=entities,
            graph_paths=all_graph_paths,
            chunks=ranked_chunks,
        )


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True, help="Natural language query")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    retriever = HybridRetriever()
    context   = retriever.retrieve(args.query, top_k=args.top_k)

    print("\n" + "="*60)
    print("GRAPH PATHS")
    print("="*60)
    for p in context.graph_paths:
        print(" →".join(p.nodes))
        for r in p.risk_descriptions:
            print(f"   Risk: {r}")

    print("\n" + "="*60)
    print("TOP CHUNKS (after re-ranking)")
    print("="*60)
    for i, c in enumerate(context.chunks, 1):
        print(f"\n[{i}] {c.ticker} {c.form_type} {c.date}")
        print(f"    semantic={c.semantic_score}  graph_boost={c.graph_boost}  final={c.final_score}")
        print(f"    {c.text[:200]}...")

    print("\n" + "="*60)
    print("FULL PROMPT (what the LLM will see)")
    print("="*60)
    print(context.build_prompt())

    retriever.close()