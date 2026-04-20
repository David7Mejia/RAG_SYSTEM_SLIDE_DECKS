"""Streamlit app — the user-facing interface."""

import streamlit as st
from retrieve import retrieve
from generate import generate_answer
from db import get_client, get_all_documents

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Vectera RAG",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Vectera Investment Document RAG")
st.caption("Ask questions across REIT investor presentations — with citations and version awareness")

# ──────────────────────────────────────────────
# Sidebar: document inventory + settings
# ──────────────────────────────────────────────
with st.sidebar:
    st.header("📁 Documents")

    # Load document list from database
    try:
        db = get_client()
        documents = get_all_documents(db)

        # Group by company
        companies = {}
        for doc in documents:
            company = doc["company"]
            if company not in companies:
                companies[company] = []
            companies[company].append(doc)

        for company in sorted(companies.keys()):
            with st.expander(f"**{company}** ({len(companies[company])} docs)"):
                for doc in companies[company]:
                    st.write(f"📄 {doc['doc_type']} — {doc['doc_date']}")
                    st.caption(f"{doc['total_pages']} pages · {doc['version_label']}")
    except Exception as e:
        st.error(f"Could not load documents: {e}")
        companies = {}

    st.divider()
    st.header("⚙️ Settings")

    top_k = st.slider("Chunks to retrieve", min_value=3, max_value=20, value=8)

    company_options = ["All companies"] + sorted(companies.keys()) if companies else ["All companies"]
    company_filter = st.selectbox("Filter by company", company_options)

# ──────────────────────────────────────────────
# Main: question input + answer display
# ──────────────────────────────────────────────

# Example questions for inspiration
with st.expander("💡 Example questions"):
    examples = [
        "What is Digital Realty's enterprise value?",
        "How has Digital Realty changed between December 2025 and March 2026?",
        "Compare occupancy rates across BXP, Public Storage, and Realty Income",
        "What drives demand for data centers according to Digital Realty?",
        "What is Public Storage's merger strategy?",
        "Are there conflicting data points across the PSA documents?",
        "What is VICI Properties' EBITDA growth since formation?",
        "Summarize key trends across all documents",
    ]
    for ex in examples:
        if st.button(ex, key=ex):
            st.session_state["question"] = ex

# Question input
question = st.text_input(
    "Ask a question:",
    value=st.session_state.get("question", ""),
    placeholder="e.g., What is BXP's dividend yield?"
)

if question:
    # Retrieve
    filter_val = None if company_filter == "All companies" else company_filter

    with st.spinner("🔍 Searching documents..."):
        chunks = retrieve(question, top_k=top_k, company=filter_val)

    if not chunks:
        st.warning("No relevant chunks found. Try a different question or remove the company filter.")
    else:
        # Generate
        with st.spinner("🤖 Generating answer..."):
            answer = generate_answer(question, chunks)

        # Display answer
        st.markdown("### Answer")
        st.markdown(answer)

        # Display retrieved sources (expandable)
        st.markdown("---")
        st.markdown("### 📎 Retrieved sources")
        st.caption(f"Showing {len(chunks)} chunks ranked by relevance")

        for i, chunk in enumerate(chunks):
            sim = chunk.get("similarity", 0)
            sim_pct = f"{sim:.0%}"
            title = chunk.get("slide_title", f"Page {chunk['page_number']}")

            header = (
                f"[{sim_pct}] **{chunk['company']}** — "
                f"{title[:60]} "
                f"({chunk['doc_date']}, p.{chunk['page_number']})"
            )

            with st.expander(header):
                col1, col2, col3 = st.columns(3)
                col1.metric("Company", chunk["company"])
                col2.metric("Date", chunk["doc_date"])
                col3.metric("Type", chunk.get("content_type", "text"))

                st.divider()

                # Show the actual chunk text (truncated if very long)
                text = chunk["content_text"]
                if len(text) > 2000:
                    st.text(text[:2000] + "\n\n... [truncated]")
                else:
                    st.text(text)

                # Show chart description if available
                if chunk.get("chart_description"):
                    st.markdown("**📊 Chart analysis:**")
                    st.text(chunk["chart_description"][:1000])
