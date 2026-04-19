"""Ingestion pipeline — run this once to process all PDFs into the database."""

import os
import time
from extract import extract_document, extract_metadata
from embed import get_embeddings_batch
from db import get_client, insert_document, insert_chunks_batch
from config import PDF_DIR


def make_doc_id(meta: dict) -> str:
    """Create a clean, unique document ID from auto-detected metadata.

    Examples:
        'digital_realty_dec_2025'
        'public_storage_merger_2026'

    Why not use the filename: filenames are messy
    ('BXP_Q4_2025_Investor_Presentation_with_Appendix_3_20_2026.pdf').
    A generated ID from structured metadata is shorter and more readable
    in citations and logs.
    """
    company_short = meta["company"].lower().replace(" ", "_")[:15]
    version = meta["version_label"]
    return f"{company_short}_{version}"


def ingest_all():
    """Process every PDF in the data/pdfs directory.

    Pipeline per document:
    1. Auto-detect metadata (company, date, type) from cover page
    2. Extract content from every page (text + tables + vision)
    3. Embed all chunks in batches
    4. Store everything in Supabase
    """
    db = get_client()
    pdf_files = [f for f in os.listdir(PDF_DIR) if f.endswith(".pdf")]

    print(f"Found {len(pdf_files)} PDFs to process")
    print("=" * 60)

    for filename in sorted(pdf_files):
        pdf_path = os.path.join(PDF_DIR, filename)

        # Step 1: Auto-detect metadata from cover page
        print(f"\n{'='*60}")
        print(f"📄 {filename}")
        print(f"  Detecting metadata...")

        meta = extract_metadata(pdf_path)
        print(f"  Company:  {meta['company']}")
        print(f"  Type:     {meta['doc_type']}")
        print(f"  Date:     {meta['doc_date']}")
        print(f"  Version:  {meta['version_label']}")

        doc_id = make_doc_id(meta)

        # Register the document
        doc_record = {
            "doc_id": doc_id,
            "filename": filename,
            **meta,
            "total_pages": None,  # Updated after extraction
        }

        # Step 2: Extract content from every page
        try:
            chunks_raw = extract_document(pdf_path, doc_id)
        except Exception as e:
            print(f"\n❌ Failed to extract {filename}: {e}")
            continue

        doc_record["total_pages"] = len(chunks_raw)
        insert_document(db, doc_record)

        if not chunks_raw:
            print(f"  No chunks extracted — skipping")
            continue

        # Step 3: Embed all chunks (batched for speed)
        print(f"  Embedding {len(chunks_raw)} chunks...")
        texts = [c["content_text"] for c in chunks_raw]

        all_embeddings = []
        for i in range(0, len(texts), 50):
            batch = texts[i:i+50]
            embeddings = get_embeddings_batch(batch)
            all_embeddings.extend(embeddings)
            time.sleep(0.5)  # Gentle rate limiting

        # Step 4: Prepare chunk records for database
        chunk_records = []
        for i, chunk in enumerate(chunks_raw):
            chunk_records.append({
                "chunk_id": f"{doc_id}_p{chunk['page_number']:03d}",
                "doc_id": doc_id,
                "page_number": chunk["page_number"],
                "slide_title": chunk.get("slide_title", ""),
                "content_type": chunk.get("content_type", "text"),
                "content_text": chunk["content_text"],
                "chart_description": chunk.get("chart_description"),
                "company": meta["company"],
                "doc_date": meta["doc_date"],
                "version_label": meta["version_label"],
                "embedding": all_embeddings[i],
            })

        # Step 5: Insert into database
        print(f"  Inserting {len(chunk_records)} chunks into database...")
        insert_chunks_batch(db, chunk_records)
        print(f"  ✅ Done: {filename}")

    print("\n" + "=" * 60)
    print("Ingestion complete!")


if __name__ == "__main__":
    ingest_all()
