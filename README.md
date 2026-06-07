graphrag-finance
=================

what this project does
----------------------

graphrag-finance is a small reproducible pipeline that turns public sec edgar filings
into a hybrid retrieval system for financial intelligence. it combines rule-based and
ner extraction, a simple knowledge graph in neo4j, semantic vectors in chromadb, and
grounded generation using a local llm served via ollama. the project is designed so a
developer can run each phase independently and inspect intermediate results.

architecture overview
---------------------

- ingest: downloads recent 10-k and 10-q filings from sec edgar and chunks the text
- nlp: runs spaCy nlp to extract companies, geographies, risk terms, and relationships
- graph: seeds and populates a neo4j graph with companies, geographies, risk factors
- vectors: embeds annotated text chunks into chromadb using sentence-transformers
- retrieval: hybrid retriever combines graph traversal with semantic search and reranking
- demo: streamlit app calls the retriever and a local llm (mistral via ollama) to show
  grounded answers and visual graph paths

data flow (high level)
----------------------

1. sec scraper in `ingest/sec_scraper.py` downloads filings into `data/raw/<TICKER>/`.
2. nlp/entity_extractor.py annotates each chunk and writes `data/processed/<TICKER>_entities.jsonl`.
3. graph/schema.py creates a neo4j schema and seeds known supplier and geography risks.
4. vector/embedder.py computes embeddings and stores them in chromadb at `data/chroma/`.
5. retrieval/hybrid.py parses a query, traverses neo4j for relevant paths, runs chroma search,
   and reranks chunks using overlap with graph entities. the resulting context is fed to the llm.
6. the streamlit demo (`app/streamlit_app.py`) visualises paths, shows retrieved chunks, and
   asks the local llm for a cited answer.

quick start (assumptions)
------------------------

these instructions assume you have python 3.10+ and a virtualenv activated. you will need
neo4j running locally, ollama (for local mistral), and basic command-line tools.

install dependencies

```bash
python -m pip install -r requirements.txt
```

required services and environment
---------------------------------

- neo4j community edition running on bolt://localhost:7687 (default credentials are in `config.py`).
- ollama running locally if you want generation: run `ollama serve` and set `OLLAMA_HOST` if needed.
- optional: large ram / gpu for faster embedding and a stronger spaCy model.

environment variables
---------------------

create a `.env` file or export vars. the important ones are:

- `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`
- `OLLAMA_HOST`, `OLLAMA_MODEL`
- `CHROMA_PERSIST_DIR` (defaults to `./data/chroma`)
- `SEC_USER_AGENT` (set to your contact email to follow sec policy)

running the pipeline
--------------------

phase 1: ingest and build graph

```bash
python main.py --phase 1 --ticker NVDA
```

this will download filings for the ticker, run spaCy extraction, and seed the neo4j graph.

phase 2: embeddings

```bash
python main.py --phase 2 --ticker NVDA
```

this reads `data/processed/<TICKER>_entities.jsonl` and upserts vectors to chromadb.

phase 3: hybrid retrieval test (cli)

```bash
python main.py --phase 3
```

phase 4: interactive demo

```bash
streamlit run app/streamlit_app.py
```

how the system answers a question 
-----------------------------------------------

when you ask a question the system does two things at once:

1. it looks at the knowledge graph to find chains of relationships between companies,
   suppliers, and countries. those chains show direct exposures and where risks sit.
2. it searches the vector database for actual text snippets from sec filings that talk
   about the same topics. it then boosts snippets that mention entities found in the graph.

the final answer is produced by a local llm that only sees the graph facts and the
selected text snippets. that keeps the output grounded to source documents.

project layout
--------------

- `main.py`         : pipeline runner for phases 1-4
- `config.py`       : central configuration and paths
- `ingest/`         : sec edgar downloader and chunking
- `nlp/`            : spaCy-based entity extraction
- `graph/`          : neo4j schema and seeding
- `vector/`         : embedding and chromadb upsert
- `retrieval/`      : hybrid retriever and reranker
- `app/streamlit_app.py` : interactive demo

notes and tips
--------------

- set `SEC_USER_AGENT` to your contact email to avoid being blocked by sec.
- run `graph/schema.py` create_constraints once before seeding a fresh neo4j db.
- spaCy model `en_core_web_sm` is used for speed. swap to `en_core_web_trf` if you want
  better accuracy but slower runs.
- chromadb persistence is configured in `config.py`. delete `data/chroma` to reset vectors.

contributing
------------

this repo is small and modular. add new companies by updating `cfg.TARGET_COMPANIES` in
`config.py`. extend `RISK_TERMS` in `nlp/entity_extractor.py` to capture more signals.


