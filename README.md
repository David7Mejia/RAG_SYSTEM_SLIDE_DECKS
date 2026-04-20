# Vectera RAG — Investment Document Question Answering

A retrieval-augmented generation system that answers natural language questions across 10 REIT investor presentations (~460 pages) with grounded citations, version awareness, and conflict detection.


---

## Quick demo

```bash
# 1. Clone and setup
git clone <repo-url> && cd vectera-rag
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Configure (copy .env.example → .env, add your keys)
cp .env.example .env
# Edit .env — add OPENAI_API_KEY, SUPABASE_URL, SUPABASE_KEY

# 3. Provision database (one time)
# In Supabase SQL editor, run the contents of setup_db.sql

# 4. Drop PDFs into data/pdfs/ and ingest
python ingest.py   # ~5–10 minutes, mostly vision extraction (cached after first run)

# 5. Launch
streamlit run app.py
```

---

## System architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Streamlit UI   │────▶│   retrieve.py   │────▶│  Supabase       │
│    (app.py)     │     │ vector search + │     │  pgvector       │
└────────┬────────┘     │ version balance │     │  460+ chunks    │
         │              └────────┬────────┘     └─────────────────┘
         │                       │
         ▼                       ▼
┌─────────────────┐     ┌─────────────────┐
│   generate.py   │◀────│   prompts.py    │
│   GPT-4o with   │     │ citation +      │
│ source chunks   │     │ version rules   │
└─────────────────┘     └─────────────────┘

                ────── INGESTION (one-time) ──────

┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  PDFs on disk   │────▶│   extract.py    │────▶│   embed.py      │
│  data/pdfs/     │     │ text+tables+    │     │ text-embedding  │
│                 │     │ vision+metadata │     │ -3-small (1536d)│
└─────────────────┘     └────────┬────────┘     └────────┬────────┘
                                 │                       │
                                 ▼                       ▼
                        ┌─────────────────┐     ┌─────────────────┐
                        │ enrich_kpi_chunk│────▶│   Supabase      │
                        │ prose preamble  │     │   upsert        │
                        │ for KPI pages   │     │                 │
                        └─────────────────┘     └─────────────────┘
```

**Why this shape:** Every stage is a plain Python module with a single responsibility. No framework abstraction between stages — retrieval is a function call to a SQL RPC, generation is a function call to OpenAI. This made debugging tractable: every quality issue was a `print()` or a SQL query away from being diagnosed.

---

## Database layer (Supabase + pgvector)

The assessment accepts Snowflake or an equivalent. I chose **Supabase with pgvector** because:

1. Postgres under the hood — familiar debugging, standard SQL
2. `pgvector` extension provides vector similarity with no separate vector DB to manage
3. Free tier is sufficient for 460 chunks
4. One SQL RPC function handles filtered retrieval (see `setup_db.sql`)

Schema has two tables:

- `documents` — one row per PDF (filename, company, date, version label, total pages)
- `chunks` — one row per page (content text, chart description, embedding, denormalized company + date + version)

Metadata is **denormalized onto chunks** so retrieval doesn't need a JOIN. This is deliberate for search workloads — the RPC returns everything the generation layer needs in one query.

The core retrieval SQL:

```sql
CREATE OR REPLACE FUNCTION match_chunks(
    query_embedding VECTOR(1536),
    match_count INT,
    match_threshold FLOAT,
    filter_company TEXT DEFAULT NULL
) RETURNS TABLE (...) AS $$
    SELECT ..., 1 - (c.embedding <=> query_embedding) AS similarity
    FROM chunks c
    WHERE 1 - (c.embedding <=> query_embedding) > match_threshold
      AND (filter_company IS NULL OR c.company = filter_company)
    ORDER BY c.embedding <=> query_embedding
    LIMIT match_count;
$$;
```

Cosine similarity via the `<=>` operator. Indexed with `ivfflat` (lists=20, tuned for ~500 rows).

---

## Ingestion pipeline

### PDF extraction — three passes per page

Investor decks mix text, tables, and chart-heavy slides. No single tool handles all three. The pipeline runs three passes:

| Pass | Tool | Purpose |
|------|------|---------|
| 1. Text | PyMuPDF | Bullet points, titles, footnotes |
| 2. Tables | pdfplumber | Structured rows/columns (top clients, financials) |
| 3. Vision | GPT-4o | Charts, KPI callout boxes, visual-first slides |

Vision is gated: pages with <200 chars of extracted text (chart-dominated slides) get sent to GPT-4o; text-heavy pages don't. The `VISION_ALL_PAGES` config flag forces vision on every page if needed. Vision responses are cached to `data/extractions/` so re-running ingestion doesn't re-pay the API cost.

**Cost for full ingestion:** ~$3.70 for 460-page vision pass, ~$0.01 embeddings. Re-ingestions are effectively free thanks to the cache.

### Chunking strategy

**One chunk per page.** Slide decks are different from prose documents — each slide is a self-contained semantic unit with its own title, data, and conclusion. Sub-page chunking (paragraph splitting, recursive text splitters) would fragment that context. Page-level chunking gives the LLM the full slide to reason over, which is what a human reading the deck would do.

Trade-off: some slides exceed ideal embedding length (very dense appendix tables). In practice this hasn't hurt retrieval on the test corpus — the slides that exceed 2K tokens tend to be financial appendices that users rarely query directly.

### KPI enrichment

Cover KPI slides (page 3 of most decks) are visually dense but textually sparse — just numbers and labels:

```
5,000+
Customers (1)
231,000+
Cross Connects (1)
```

Text like this embeds poorly: there's no semantic context for the embedding model to match against a natural-language query like "how many customers does Digital Realty have?". The `enrich_kpi_chunk()` function detects KPI-dense pages (high ratio of short lines + numbers, typically in the first 5 pages) and prepends a descriptive prose paragraph:

> "This is a company overview KPI summary from Digital Realty's December 2025 investor presentation, page 3. The key metrics shown on this slide are: 5,000+ Customers; 231,000+ Cross Connects; 50+ Metros; 300+ Data Centers..."

This meaningfully improved retrieval ranking for cover slides — before enrichment, p3 would be outranked by narrative slides that merely mentioned "customers"; after enrichment, p3 surfaces for customer-count queries.

### Metadata extraction

Every chunk inherits `company`, `doc_date`, and `version_label` from its parent document. These power citation format, version-aware prompting, and conflict detection.

The extraction uses a **two-layer strategy**:

1. `METADATA_OVERRIDES` dict — hand-curated entries for the 10 known demo PDFs. Guarantees perfect citations.
2. Multi-signal LLM extraction — runs only when the filename isn't in the override dict. Aggregates signals from PDF XMP properties, footer text across sampled pages, last-page disclaimers, and regex-extracted URLs/emails/tickers. The LLM reconciles these into a canonical answer.

The override pattern is deliberate. The LLM fallback is what handles new documents gracefully (dropping an 11th PDF into the folder during the demo would auto-detect metadata). But for the known set, explicit curation is the right engineering call — it takes 30 seconds to add an entry and eliminates a class of failure.

**See "What would change at scale" below for the production approach.**

---

## Retrieval approach

Base flow: embed the query, vector-search chunks by cosine similarity, return top-K.

Two quality enhancements layered on top:

### 1. Multi-version balancing

When a company has multiple document versions (Digital Realty Dec 2025 + March 2026, Public Storage Company Update + Merger) and top-K results only include chunks from one version, the retrieval actively fetches the top-scoring chunk from the missing version. This ensures the generation prompt sees both versions whenever a company has multiple — which is what enables the version-awareness capability.

### 2. Multi-company balancing

When a query explicitly names 2+ companies ("Compare BXP, Digital Realty, and Realty Income"), the retrieval splits top-K across the mentioned companies instead of letting one company's chunks dominate. Without this, semantically-strong content from one company can crowd out the others and produce answers that drop a company entirely.

### Tuning

- `TOP_K = 15` (generous — give the LLM enough context to compare versions)
- `SIMILARITY_THRESHOLD = 0.15` (low — 0.3 was dropping legitimately relevant results)

These values were tuned against the eval suite (`test_eval.py`).

---

## Generation layer

Single OpenAI call with GPT-4o. The system prompt enforces:

- **Citation format** — every factual claim must end with `[Source: {company} — {doc_date}, Page {page_number}]`
- **Version awareness** — when chunks are from multiple versions, answers must specify which version each data point comes from
- **Conflict handling** — never silently average or pick one of two conflicting values; present both with attribution
- **Graceful refusal** — if no chunks support an answer, explicitly say so rather than hallucinate

Temperature is 0.1 — just enough randomness to avoid repetitive outputs, low enough to stay factual.

---

## Handling the three graded capabilities

### 1. Version awareness

**Approach:** Every chunk carries `version_label` metadata. Retrieval actively balances chunks across versions. Generation prompt explicitly requires per-version attribution.

**Works well:** Queries like "What is Digital Realty's current customer count?" correctly return both versions with their different values (5,000+ in Dec 2025 vs 5,500+ in March 2026) and clearly label which is which.

**Known weakness:** Queries that explicitly name dates ("Compare December 2025 and March 2026") can cause retrieval to prioritize chunks whose text mentions those dates over chunks that contain the actual metric. See "Known limitations" below for the full write-up.

### 2. Cross-document reasoning and conflicts

**Approach:** When a query names multiple companies, retrieval fetches chunks per company to ensure balanced representation. The generation prompt forbids merging conflicting facts and requires explicit attribution.

**Works well:** Three-way company comparisons return structured answers with clear per-company sections and citations. PSA Company Update vs Merger Presentation queries surface the different strategic emphases of each document.

**Limitation:** Conflict detection is prompt-driven, not algorithmic. If two chunks with genuinely conflicting numbers both make it into the context, the LLM reliably flags the conflict. If only one of the two makes it into top-K, the conflict is invisible to the system. A more robust approach would use structured fact extraction (extract [metric, value, source] tuples from every chunk at ingestion time) and detect conflicts in the structured data — out of scope for this assessment.

### 3. Charts, tables, and structured content

**Approach:**
- **Tables** — pdfplumber extracts structured table data; results are formatted as pipe-separated rows and added to the chunk text so they're searchable
- **Charts** — GPT-4o vision extracts comprehensive text descriptions of every chart with "extract every visible number and data point" prompting
- **KPI callouts** — covered by the KPI enrichment step, which surfaces summary metrics that would otherwise embed poorly

**Works well:** "What is Digital Realty's forecast for data center demand through 2030?" correctly retrieves the chart page and extracts the 2.7x growth figure. "Who are BXP's top clients by annualized rental obligations?" returns the full Salesforce/Google/Akamai table with exact percentages.

**Acknowledged limitation:** Chart extraction quality depends on GPT-4o's vision accuracy. For very dense charts with small-font labels, some values may be approximate. The system does not currently annotate answers with "this data was extracted from a chart and may be approximate" — this would be a useful addition for a research-grade tool.

---

## Known limitations

### Citation hallucination on explicit-date queries

When a query explicitly references dates (e.g. "Compare December 2025 and March 2026"), retrieval can prioritize chunks whose *content* mentions those dates over chunks that contain the actual metric being asked about. For example: Digital Realty's page 5 ("Global Capacity") contains the footnote "As of September 30, 2025" which semantically matches the "December 2025" date reference — but that slide is about IT capacity, not customer count.

If the wrong chunk ranks higher than the correct KPI chunk, the LLM sees the metric in *some* retrieved context and attaches a citation to the wrong page. The user sees a confident-looking answer with a plausible citation that doesn't actually support the claim.

**Mitigation in the current system:** The prompt requires citations, flags conflicts, and prefers chunks where the metric is the primary subject. These reduce but don't eliminate the issue.

**Production fix:** Add a reranker (Cohere Rerank v3.5 or a cross-encoder) between retrieval and generation. Rerankers score query-chunk relevance by reading them *together*, not by comparing pre-computed embeddings. This directly solves the "close semantic match but wrong factual content" failure mode. A post-generation citation verification step (check that each cited page actually contains the claimed fact before returning the answer) would be an additional safety net.

### Metadata detection is curated for known documents

The 10 demo documents are served by a manual `METADATA_OVERRIDES` dict. For documents not in the dict, a multi-signal LLM extractor handles company/date/type detection. This works for most well-formed investor decks but can fail on unusual filenames or decks without clear company identifiers in their PDF metadata.

**Production fix:** See "What would change at scale" — confidence scoring, human review queue, corrections learning.

### Single-pass retrieval

The system does not perform query rewriting, decomposition, or iterative retrieval. A query like "Compare the dividend strategies of all companies" is handled as one vector search. A more capable system would decompose it into per-company sub-queries and merge the results.

### No access control

Per the assessment's optional consideration — not implemented. See "Access control approach" below.

---

## What would change at scale

Evaluating this honestly — below are the specific pieces I'd redesign if this were a production system serving many clients and many documents.

### Metadata detection

Replace the override dict with a pipeline:

1. **Multi-signal extraction** — aggregate filename, PDF XMP properties, first-page text, last-page text (disclaimers), footer samples from multiple pages, URLs, emails, and ticker symbols. Pass all of this to an LLM with instructions to reconcile across signals.
2. **Confidence scoring** — LLM returns confidence per field. Any field below 0.7 confidence is routed to a human review queue.
3. **Corrections database** — every human correction becomes training data. Before running the LLM, vector-search past corrections for similar filename patterns and apply learned patterns first.
4. **Company identity resolution** — maintain a `companies` reference table with canonical name, aliases, ticker, domain, and optionally a logo embedding for image-based matching. Free-form LLM output resolves to this canonical table ("Boston Properties, Inc." → "BXP").

### Retrieval quality

1. **Hybrid search** — combine vector similarity with BM25 keyword search. Fixes vocabulary mismatch issues ("top 5 clients" when the slide says "Top 20 Clients").
2. **Reranker** — Cohere Rerank v3.5 or a cross-encoder between retrieval and generation. Single biggest quality win for any RAG system; directly addresses the citation hallucination issue.
3. **Query rewriting** — LLM expands user queries into 2-3 alternative phrasings with financial-industry vocabulary before search.
4. **Query decomposition** — for multi-entity or multi-metric queries, split into sub-queries, retrieve for each, merge.

### Chunking

Current page-level chunking is good enough for slide decks but breaks down on long-form documents. Move to a **hierarchical chunking** model:

- Document-level summary chunk (synthesized, searchable separately)
- Section-level chunks (grouped pages, e.g. "Executive Summary" or "Financial Results")
- Page-level chunks (current approach)

Retrieval queries all three levels; document-level matches prime the LLM with context while section/page-level matches provide specific facts.

### Generation

1. **Structured output** — have the LLM return answers in a structured format (claims with sources) rather than free text. Post-generation, verify each cited chunk actually contains the claimed fact. If verification fails, retry or downgrade confidence.
2. **Agentic retrieval** — use LangGraph (or tool-calling) for multi-step reasoning: the LLM decides whether to re-query, filter by company, or request a specific page. The current system is a static pipeline; production queries need a decision loop.

### Observability

Every query should log: the query, the expanded sub-queries, the retrieved chunks with scores, the reranker output, the generated answer, and citation verification results. A drift dashboard lets you see when retrieval quality degrades over time (new document patterns, embedding drift, etc.).

### Access control approach

Per the optional consideration — multi-tenant access control for when documents belong to different clients:

1. **Row-level security on chunks.** Every chunk carries a `client_id`. Supabase RLS policies enforce that users only see chunks for their client_id.
2. **JWT-scoped queries.** Every `match_chunks` RPC call runs under a JWT that encodes `client_id`. The RPC function filters chunks to that client before similarity search — not after.
3. **Shared canonical data, per-client overlays.** Public documents (third-party reports, regulatory filings) live in a shared pool. Private documents live in per-client pools. Queries can union both or restrict to private.
4. **Audit logging.** Every chunk retrieval is logged with user, query, client_id, and chunk_id. Required for compliance in financial research tools.
5. **Vector search security implication.** A naive implementation that searches everything then filters leaks information via timing and rate limits. The filter MUST happen inside the RPC, before the similarity search — which is why the current `match_chunks` function takes `filter_company` as a parameter rather than filtering results post-hoc.

---

## Repository structure

```
vectera-rag/
├── app.py              # Streamlit UI
├── ingest.py           # One-time: PDF → embeddings → database
├── extract.py          # PDF text + tables + vision + metadata
├── embed.py            # OpenAI embedding wrapper
├── retrieve.py         # Vector search + version/company balancing
├── generate.py         # GPT-4o answer generation
├── prompts.py          # System prompts and templates
├── db.py               # Supabase client + query helpers
├── config.py           # API keys, thresholds, paths
├── setup_db.sql        # Database schema (run once in Supabase SQL editor)
├── test_eval.py        # Evaluation suite for the three graded capabilities
├── requirements.txt
├── .env.example
└── data/
    ├── pdfs/           # Input PDFs (10 files)
    ├── pages/          # Rasterized page images (auto-generated)
    └── extractions/    # Cached vision model outputs (auto-generated)
```

### Running the eval suite

```bash
python test_eval.py
```

Runs 8 test cases covering version awareness (×2), cross-document comparison, conflict detection, chart extraction, table extraction, KPI extraction, and graceful failure. Signal-based scoring (checks for expected keywords in generated answers). Not a substitute for manual QA — see the citation hallucination note above for a case the signal check misses.

---

## Tech choices and tradeoffs


**Why page-level chunking instead of recursive text splitting:** Slide decks are page-addressable by design. Each page is a self-contained unit with a title and conclusion. Sub-page chunking fragments the semantic context the LLM needs to reason about a slide.

**Why denormalized metadata on chunks:** Search workloads don't want JOINs. The RPC returns everything generation needs in one query.

**Why Supabase over Snowflake:** Free tier, Postgres semantics I already know, pgvector built in. The assessment accepts either, and Supabase ships faster for a take-home while demonstrating the same engineering principles.

**Why GPT-4o for vision instead of a specialized tool:** GPT-4o handles mixed charts + KPI boxes + footnotes + narrative with a single API call. Specialized chart-parsing libraries (like DePlot) are more accurate on pure chart data but would add a routing layer and miss the surrounding context. For investor decks where slides mix multiple content types, a generalist vision model is the right default.

---

## What I'd do with another day

In priority order:

1. **Add Cohere Rerank** — single biggest quality lever; directly solves the citation hallucination issue described above.
2. **Query rewriting** — 20 minutes of work, measurable improvement on vocabulary-mismatch queries.
3. **Structured output + citation verification** — have the LLM return structured claims, verify each against the cited chunk before returning.
4. **Expand the eval suite** — add adversarial test cases (wrong-date queries, conflicting numbers, ambiguous company references) and track accuracy over iterations.
5. **Hierarchical chunking** — document and section summaries alongside page chunks, enabling better handling of broad questions like "summarize the key themes across all documents."

Full list is covered under "What would change at scale" above.

---

## Final note

The assessment says "we are evaluating your thinking, approach, and execution — not expecting a perfect system." This README and the accompanying code represent my honest attempt at showing both what works and what doesn't. The eval suite passes 8/8 signal checks but I've documented the edge cases where the system's confidence exceeds its correctness. I'd rather surface those honestly than hide them.
