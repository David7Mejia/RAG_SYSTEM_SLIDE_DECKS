"""Ingestion pipeline — run this once to process all PDFs into the database."""

import os
import time
from extract import extract_document, extract_metadata, enrich_kpi_chunk
from embed import get_embeddings_batch
from db import get_client, insert_document, insert_chunks_batch
from config import PDF_DIR


def make_doc_id(meta: dict) -> str:
    """Create a clean, unique document ID from metadata."""
    company_short = meta["company"].lower().replace(" ", "_")[:15]
    version = meta["version_label"]
    return f"{company_short}_{version}"


def ingest_all():
    """Process every PDF in the data/pdfs directory."""
    print(f"Starting ingestion from {PDF_DIR}")
    db = get_client()
    pdf_files = [f for f in os.listdir(PDF_DIR) if f.endswith(".pdf")]

    print(f"Found {len(pdf_files)} PDFs to process")
    print("=" * 60)

    for filename in sorted(pdf_files):
        pdf_path = os.path.join(PDF_DIR, filename)

        print(f"\n{'='*60}")
        print(f"📄 {filename}")
        print(f"  Detecting metadata...")

        meta = extract_metadata(pdf_path)
        print(f"  Company:  {meta['company']}")
        print(f"  Type:     {meta['doc_type']}")
        print(f"  Date:     {meta['doc_date']}")
        print(f"  Version:  {meta['version_label']}")

        doc_id = make_doc_id(meta)

        # Clean up stale rows from a previous ingestion
        try:
            stale = db.table("documents").select("doc_id").eq("filename", filename).execute().data
            for old in stale:
                if old["doc_id"] != doc_id:
                    db.table("chunks").delete().eq("doc_id", old["doc_id"]).execute()
                    db.table("documents").delete().eq("doc_id", old["doc_id"]).execute()
                    print(f"  🧹 Cleaned up stale rows for doc_id={old['doc_id']}")
        except Exception as e:
            print(f"  ⚠️  Stale-row cleanup skipped: {e}")

        doc_record = {
            "doc_id": doc_id,
            "filename": filename,
            **meta,
            "total_pages": None,
        }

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

        print(f"  Enriching KPI chunks...")
        chunks_raw = [
            enrich_kpi_chunk(c, company=meta["company"], doc_date=meta["doc_date"])
            for c in chunks_raw
        ]

        print(f"  Embedding {len(chunks_raw)} chunks...")
        texts = [c["content_text"] for c in chunks_raw]

        all_embeddings = []
        for i in range(0, len(texts), 50):
            batch = texts[i:i+50]
            embeddings = get_embeddings_batch(batch)
            all_embeddings.extend(embeddings)
            time.sleep(0.5)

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

        print(f"  Inserting {len(chunk_records)} chunks into database...")
        insert_chunks_batch(db, chunk_records)
        print(f"  ✅ Done: {filename}")

    print("\n" + "=" * 60)
    print("Ingestion complete!")


if __name__ == "__main__":
    ingest_all()
