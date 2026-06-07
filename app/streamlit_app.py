"""
app/streamlit_app.py  —  Phase 4: interactive demo.

Run with:
  streamlit run app/streamlit_app.py

Features:
  - Type any financial query
  - See the knowledge graph paths that were traversed
  - See which chunks were retrieved and their scores
  - Get a cited, grounded answer from local Mistral (via Ollama)
"""

import sys
import json
from pathlib import Path

import streamlit as st
import requests
from pyvis.network import Network
import streamlit.components.v1 as components

# Make sure project root is on path when running from app/
sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval.hybrid import HybridRetriever, HybridContext
from config import cfg


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="GraphRAG Financial Intelligence",
    page_icon="🔬",
    layout="wide",
)

st.title("GraphRAG Financial Intelligence Platform")
st.caption("Hybrid graph + semantic retrieval · Grounded generation · Mistral (local)")


# ── Cache the retriever so it only loads once ─────────────────────────────────

@st.cache_resource
def load_retriever():
    return HybridRetriever()


# ── Ollama generation ─────────────────────────────────────────────────────────

def generate_answer(prompt: str) -> str:
    """
    Call local Ollama API with the assembled prompt.
    Returns the generated text or an error message.
    """
    try:
        resp = requests.post(
            f"{cfg.OLLAMA_HOST}/api/generate",
            json={
                "model":  cfg.OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,   # low temp = factual, less creative
                    "num_predict": 600,
                }
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json().get("response", "No response from model.")
    except requests.exceptions.ConnectionError:
        return (
            "❌ Could not connect to Ollama. "
            "Make sure Ollama is running: open a terminal and run `ollama serve`"
        )
    except Exception as e:
        return f"❌ Error calling Ollama: {e}"


# ── Graph visualisation ───────────────────────────────────────────────────────

def render_graph(context: HybridContext) -> str:
    """Build a pyvis graph from the retrieved paths and return HTML."""
    net = Network(
        height="380px",
        width="100%",
        bgcolor="#0e1117",
        font_color="white",
        directed=True,
    )
    net.set_options("""
    {
      "physics": {"stabilization": {"iterations": 100}},
      "edges":   {"arrows": {"to": {"enabled": true, "scaleFactor": 0.6}},
                  "color":  {"color": "#555555"},
                  "smooth": {"type": "curvedCW", "roundness": 0.2}},
      "nodes":   {"font": {"size": 13}}
    }
    """)

    added_nodes = set()

    def add_node(label, color, shape="dot", size=20):
        if label not in added_nodes:
            net.add_node(label, label=label, color=color,
                         shape=shape, size=size)
            added_nodes.add(label)

    for path in context.graph_paths:
        nodes = path.nodes
        rels  = path.relationships

        for i, node in enumerate(nodes):
            if not node:
                continue
            if i == 0:
                add_node(node, "#4F8EF7", shape="box", size=25)
            elif "risk" in node.lower() or "factor" in node.lower():
                add_node(node, "#F7694F", shape="diamond", size=18)
            elif node in ("Taiwan", "China", "USA", "Netherlands", "Japan"):
                add_node(node, "#F7C948", shape="ellipse", size=20)
            else:
                add_node(node, "#4FC78E", shape="dot", size=20)

        for i in range(len(nodes) - 1):
            if nodes[i] and nodes[i+1]:
                rel = rels[i] if i < len(rels) else "RELATED_TO"
                net.add_edge(nodes[i], nodes[i+1], label=rel,
                             font={"size": 10, "color": "#aaaaaa"})

        # Add risk factor nodes
        for risk in path.risk_descriptions:
            short = risk[:40] + "..." if len(risk) > 40 else risk
            add_node(short, "#F7694F", shape="triangle", size=14)
            last_node = nodes[-1] if nodes else None
            if last_node:
                net.add_edge(last_node, short, label="HAS_RISK",
                             font={"size": 9, "color": "#aaaaaa"})

    return net.generate_html()


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Settings")

    top_k = st.slider("Chunks to retrieve", min_value=3, max_value=10, value=5)

    st.divider()
    st.subheader("Example queries")

    example_queries = [
        "How is NVIDIA exposed to supply chain risks through Taiwan?",
        "What export control risks does NVIDIA face?",
        "What are NVIDIA's main manufacturing dependencies?",
        "How could geopolitical tensions affect NVIDIA's revenue?",
    ]
    for q in example_queries:
        if st.button(q, use_container_width=True):
            st.session_state["query_input"] = q

    st.divider()
    st.subheader("Stack")
    st.markdown("""
- **Graph DB**: Neo4j Community
- **Vector DB**: ChromaDB
- **Embeddings**: all-MiniLM-L6-v2
- **LLM**: Mistral via Ollama
- **NER**: spaCy
- **Data**: SEC EDGAR
    """)


# ── Main query interface ──────────────────────────────────────────────────────

query = st.text_input(
    "Ask a financial intelligence question:",
    value=st.session_state.get("query_input", ""),
    placeholder="e.g. How is NVIDIA exposed to supply chain risks through Taiwan?",
    key="query_input",
)

run_btn = st.button("🔍 Analyse", type="primary", use_container_width=False)

if run_btn and query.strip():

    retriever = load_retriever()

    with st.spinner("Running hybrid retrieval..."):
        context = retriever.retrieve(query.strip(), top_k=top_k)

    # ── Layout: graph left, answer right ─────────────────────────────────────
    col_graph, col_answer = st.columns([1, 1], gap="large")

    with col_graph:
        st.subheader(" Knowledge graph paths")

        if context.graph_paths:
            graph_html = render_graph(context)
            components.html(graph_html, height=400)

            with st.expander("Raw graph paths"):
                for p in context.graph_paths:
                    path_str = " → ".join(p.nodes)
                    st.markdown(f"**{path_str}**")
                    for r in p.risk_descriptions:
                        st.markdown(f"- {r}")
        else:
            st.info("No graph paths found for this query. Try including a company name like NVIDIA.")

    with col_answer:
        st.subheader(" Generated answer")

        with st.spinner("Generating answer with Mistral..."):
            prompt  = context.build_prompt()
            answer  = generate_answer(prompt)

        st.markdown(answer)

    # ── Retrieved chunks ──────────────────────────────────────────────────────
    st.divider()
    st.subheader(" Retrieved evidence chunks")

    for i, chunk in enumerate(context.chunks, 1):
        score_color = "🟢" if chunk.final_score > 0.6 else "🟡" if chunk.final_score > 0.4 else "🔴"
        with st.expander(
            f"{score_color} [{i}] {chunk.ticker} · {chunk.form_type} · {chunk.date} "
            f"| score: {chunk.final_score}"
        ):
            col1, col2, col3 = st.columns(3)
            col1.metric("Semantic score", chunk.semantic_score)
            col2.metric("Graph boost",    chunk.graph_boost)
            col3.metric("Final score",    chunk.final_score)
            st.markdown("**Text:**")
            st.text(chunk.text[:800])

    # ── Debug: full prompt ────────────────────────────────────────────────────
    with st.expander("Full prompt sent to LLM"):
        st.code(prompt, language="markdown")

elif run_btn and not query.strip():
    st.warning("Please enter a query first.")