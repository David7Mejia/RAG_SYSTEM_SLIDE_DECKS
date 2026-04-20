-- Enable pgvector (Supabase has it pre-installed, just needs enabling)
CREATE EXTENSION IF NOT EXISTS vector;

-- Documents table: one row per PDF
-- Parent record; every chunk references a document
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,          -- 'digital_realty_mar_2026'
    filename TEXT NOT NULL,           -- original filename
    company TEXT NOT NULL,            -- 'Digital Realty', 'BXP', etc.
    doc_type TEXT,                    -- 'investor_presentation', 'merger_presentation', etc.
    doc_date TEXT,                    -- 'March 2026', 'Q4 2025', 'December 2025'
    version_label TEXT,               -- 'mar_2026', 'dec_2025' — disambiguates same company/different date
    total_pages INTEGER,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Chunks table: one row per page
-- This is where retrieval happens; metadata is denormalized for filter-first search
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT REFERENCES documents(doc_id),
    page_number INTEGER NOT NULL,
    slide_title TEXT,                 -- extracted title of the slide
    content_type TEXT DEFAULT 'text', -- 'text' | 'table' | 'chart' | 'kpi' | 'mixed'
    content_text TEXT NOT NULL,       -- the searchable text content (includes KPI enrichment preamble)
    chart_description TEXT,           -- vision model output for chart pages (supplements content_text)
    company TEXT NOT NULL,            -- denormalized from documents for fast filtering
    doc_date TEXT,                    -- denormalized
    version_label TEXT,               -- denormalized
    embedding VECTOR(1536),           -- text-embedding-3-small produces 1536-dim vectors
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Vector similarity index
-- ivfflat is fast for <100K rows; lists ~ sqrt(n_rows). For 500 rows, 20 is the right bucket.
-- For production scale (millions of rows), switch to HNSW.
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 20);

-- Metadata indexes for filtered retrieval
CREATE INDEX IF NOT EXISTS idx_chunks_company ON chunks(company);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);

-- Core retrieval RPC: vector similarity with optional company filter
-- This is what retrieve.py calls. Filtering happens INSIDE the query
-- (not post-hoc) so pgvector can use the metadata index.
CREATE OR REPLACE FUNCTION match_chunks(
    query_embedding VECTOR(1536),
    match_count INT DEFAULT 10,
    match_threshold FLOAT DEFAULT 0.15,
    filter_company TEXT DEFAULT NULL
)
RETURNS TABLE (
    chunk_id TEXT,
    doc_id TEXT,
    page_number INT,
    slide_title TEXT,
    content_type TEXT,
    content_text TEXT,
    chart_description TEXT,
    company TEXT,
    doc_date TEXT,
    version_label TEXT,
    similarity FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        c.chunk_id,
        c.doc_id,
        c.page_number,
        c.slide_title,
        c.content_type,
        c.content_text,
        c.chart_description,
        c.company,
        c.doc_date,
        c.version_label,
        1 - (c.embedding <=> query_embedding) AS similarity
    FROM chunks c
    WHERE 1 - (c.embedding <=> query_embedding) > match_threshold
      AND (filter_company IS NULL OR c.company = filter_company)
    ORDER BY c.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;
