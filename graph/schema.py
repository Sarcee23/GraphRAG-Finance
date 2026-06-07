"""
graph/schema.py  —  Neo4j node/edge definitions and the builder that populates them.

Node types:
  (:Company)      — NVDA, TSMC, AAPL ...
  (:Person)       — executives, board members
  (:Geography)    — countries, regions, cities
  (:RiskFactor)   — supply chain, geopolitical, financial risks
  (:Filing)       — the SEC document a fact came from
  (:Chunk)        — text chunk (linked to Filing, used by hybrid retrieval)

Edge types:
  (Company)-[:SUPPLIES]->(Company)
  (Company)-[:COMPETES_WITH]->(Company)
  (Company)-[:MANUFACTURES_IN]->(Geography)
  (Company)-[:OPERATES_IN]->(Geography)
  (Company)-[:EMPLOYS]->(Person)
  (Company)-[:HAS_RISK]->(RiskFactor)
  (Geography)-[:HAS_RISK]->(RiskFactor)
  (Filing)-[:FILED_BY]->(Company)
  (Chunk)-[:PART_OF]->(Filing)
  (Chunk)-[:MENTIONS]->(Company|Person|Geography|RiskFactor)

Usage:
  from graph.schema import GraphBuilder
  gb = GraphBuilder()
  gb.create_constraints()
  gb.upsert_company("NVIDIA", ticker="NVDA")
"""

from neo4j import GraphDatabase
from config import cfg


# ── Known supplier relationships ─────────────────────────────────────────────
# Seed the graph with facts we know are true before NLP extraction.
# NLP will expand this; this gives us a reliable backbone.

KNOWN_RELATIONSHIPS = [
    # (source_ticker, edge_type, target_ticker, properties)
    ("NVDA", "MANUFACTURES_VIA", "TSM",  {"note": "primary foundry, N4/N3 process"}),
    ("NVDA", "MANUFACTURES_VIA", "TSM",  {"note": "CoWoS advanced packaging"}),
    ("AAPL", "MANUFACTURES_VIA", "TSM",  {"note": "A-series chips"}),
    ("MSFT", "CLOUD_COMPETES",   "AAPL", {"note": "cloud + devices"}),
]

KNOWN_GEO_RISKS = [
    # (geography, risk_category, description)
    ("Taiwan", "geopolitical",    "Taiwan Strait tension; proximity to China"),
    ("Taiwan", "single_point",    "60%+ of advanced semiconductor fab globally"),
    ("Taiwan", "natural_disaster","Located on seismic fault line; typhoon risk"),
]


# ── GraphBuilder ──────────────────────────────────────────────────────────────

class GraphBuilder:
    def __init__(self):
        self.driver = GraphDatabase.driver(
            cfg.NEO4J_URI,
            auth=(cfg.NEO4J_USER, cfg.NEO4J_PASSWORD)
        )

    def close(self):
        self.driver.close()

    def _run(self, query: str, **params):
        with self.driver.session() as session:
            return session.run(query, **params).data()

    # ── Schema setup ─────────────────────────────────────────────────────────

    def create_constraints(self):
        """
        Create uniqueness constraints — prevents duplicate nodes when we
        upsert the same company from multiple filings.
        Run this ONCE when setting up the DB.
        """
        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Company)    REQUIRE c.ticker IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (p:Person)     REQUIRE p.name   IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (g:Geography)  REQUIRE g.name   IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (r:RiskFactor) REQUIRE r.id     IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (f:Filing)     REQUIRE f.id     IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (ch:Chunk)     REQUIRE ch.id    IS UNIQUE",
        ]
        for c in constraints:
            self._run(c)
        print("Constraints created.")

    # ── Node upserts (MERGE = insert if not exists, update if exists) ─────────

    def upsert_company(self, name: str, ticker: str = None, **props) -> None:
        self._run(
            """
            MERGE (c:Company {ticker: $ticker})
            SET c.name   = $name,
                c.ticker = $ticker,
                c += $props
            """,
            ticker=ticker or name, name=name, props=props
        )

    def upsert_person(self, name: str, title: str = None,
                      company_ticker: str = None) -> None:
        self._run(
            """
            MERGE (p:Person {name: $name})
            SET p.title = $title
            """,
            name=name, title=title
        )
        if company_ticker:
            self._run(
                """
                MATCH (c:Company {ticker: $ticker})
                MATCH (p:Person  {name:   $name})
                MERGE (c)-[:EMPLOYS {title: $title}]->(p)
                """,
                ticker=company_ticker, name=name, title=title
            )

    def upsert_geography(self, name: str, region: str = None) -> None:
        self._run(
            """
            MERGE (g:Geography {name: $name})
            SET g.region = $region
            """,
            name=name, region=region
        )

    def upsert_risk(self, risk_id: str, category: str,
                    description: str = None) -> None:
        self._run(
            """
            MERGE (r:RiskFactor {id: $id})
            SET r.category    = $category,
                r.description = $description
            """,
            id=risk_id, category=category, description=description
        )

    # ── Edge creators ─────────────────────────────────────────────────────────

    def link_company_geo(self, ticker: str, geo_name: str,
                         rel_type: str = "OPERATES_IN") -> None:
        """e.g. NVIDIA -[:MANUFACTURES_IN]-> Taiwan"""
        self._run(
            f"""
            MATCH (c:Company   {{ticker: $ticker}})
            MATCH (g:Geography {{name:   $geo}})
            MERGE (c)-[:{rel_type}]->(g)
            """,
            ticker=ticker, geo=geo_name
        )

    def link_geo_risk(self, geo_name: str, risk_id: str) -> None:
        """e.g. Taiwan -[:HAS_RISK]-> GeopoliticalRisk"""
        self._run(
            """
            MATCH (g:Geography  {name: $geo})
            MATCH (r:RiskFactor {id:   $risk_id})
            MERGE (g)-[:HAS_RISK]->(r)
            """,
            geo=geo_name, risk_id=risk_id
        )

    def link_company_risk(self, ticker: str, risk_id: str,
                          source: str = None) -> None:
        self._run(
            """
            MATCH (c:Company    {ticker: $ticker})
            MATCH (r:RiskFactor {id:     $risk_id})
            MERGE (c)-[:HAS_RISK {source: $source}]->(r)
            """,
            ticker=ticker, risk_id=risk_id, source=source
        )

    def link_company_supplier(self, buyer_ticker: str,
                               supplier_ticker: str, note: str = None) -> None:
        self._run(
            """
            MATCH (buyer:Company    {ticker: $buyer})
            MATCH (supplier:Company {ticker: $supplier})
            MERGE (buyer)-[:MANUFACTURES_VIA {note: $note}]->(supplier)
            """,
            buyer=buyer_ticker, supplier=supplier_ticker, note=note
        )

    def add_chunk_node(self, chunk_id: str, text: str, filing_id: str,
                       ticker: str, metadata: dict = None) -> None:
        """
        Store each text chunk as a node — this is what links the vector store
        to the graph. chunk_id should match the ChromaDB document ID.
        """
        self._run(
            """
            MERGE (ch:Chunk {id: $chunk_id})
            SET ch.text     = $text,
                ch.ticker   = $ticker,
                ch.metadata = $metadata
            WITH ch
            MATCH (f:Filing {id: $filing_id})
            MERGE (ch)-[:PART_OF]->(f)
            """,
            chunk_id=chunk_id, text=text[:500],  # store preview only
            filing_id=filing_id, ticker=ticker,
            metadata=str(metadata)
        )

    # ── Seed from known relationships ─────────────────────────────────────────

    def seed_known_graph(self) -> None:
        """
        Populate the graph with our manually-curated baseline facts
        before NLP extraction adds the rest.
        """
        print("Seeding known company nodes...")
        company_names = {
            "NVDA": "NVIDIA",  "TSM":  "TSMC",
            "AAPL": "Apple",   "MSFT": "Microsoft", "ASML": "ASML",
        }
        for ticker, name in company_names.items():
            self.upsert_company(name, ticker=ticker)

        print("Seeding known relationships...")
        for src, edge, tgt, props in KNOWN_RELATIONSHIPS:
            self.link_company_supplier(src, tgt, note=props.get("note"))

        print("Seeding geographies + risks...")
        for geo, category, description in KNOWN_GEO_RISKS:
            self.upsert_geography(geo)
            risk_id = f"{geo.lower().replace(' ','_')}_{category}"
            self.upsert_risk(risk_id, category, description)
            self.link_geo_risk(geo, risk_id)

        # Link NVIDIA and Apple to Taiwan via TSMC's geography
        for ticker in ("NVDA", "AAPL"):
            self.link_company_geo(ticker, "Taiwan", "MANUFACTURES_IN")
            for _, category, _ in KNOWN_GEO_RISKS:
                risk_id = f"taiwan_{category}"
                self.link_company_risk(ticker, risk_id, source="known_relationship")

        print("Graph seeded successfully.")

    # ── Useful queries for debugging ──────────────────────────────────────────

    def get_company_risks(self, ticker: str) -> list[dict]:
        """Return all risk factors reachable from a company (direct + via geo)."""
        return self._run(
            """
            MATCH (c:Company {ticker: $ticker})
            OPTIONAL MATCH (c)-[:HAS_RISK]->(r1:RiskFactor)
            OPTIONAL MATCH (c)-[:MANUFACTURES_IN|OPERATES_IN]->(g:Geography)
                           -[:HAS_RISK]->(r2:RiskFactor)
            RETURN c.name AS company,
                   collect(DISTINCT r1.description) AS direct_risks,
                   collect(DISTINCT r2.description) AS geo_risks,
                   collect(DISTINCT g.name)         AS geographies
            """,
            ticker=ticker
        )

    def get_supply_chain_path(self, ticker: str) -> list[dict]:
        """Traverse full supply chain from a company (up to 3 hops)."""
        return self._run(
            """
            MATCH path = (c:Company {ticker: $ticker})
                -[:MANUFACTURES_VIA|SUPPLIES*1..3]->(supplier:Company)
            RETURN [node IN nodes(path) | node.name] AS path,
                   length(path) AS hops
            ORDER BY hops
            """,
            ticker=ticker
        )


# ── Quick setup script ────────────────────────────────────────────────────────

if __name__ == "__main__":
    gb = GraphBuilder()
    gb.create_constraints()
    gb.seed_known_graph()

    print("\nVerifying — NVIDIA risks:")
    for row in gb.get_company_risks("NVDA"):
        print(" ", row)

    print("\nNVIDIA supply chain paths:")
    for row in gb.get_supply_chain_path("NVDA"):
        print(" ", " → ".join(row["path"]))

    gb.close()