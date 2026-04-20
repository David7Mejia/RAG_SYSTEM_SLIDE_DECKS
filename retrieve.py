"""Retrieval layer — find relevant chunks for a given question."""

from db import get_client, search_chunks, get_all_documents
from embed import get_embedding
from config import TOP_K


def retrieve(query: str, top_k: int = None, company: str = None) -> list[dict]:
    """Retrieval with multi-version awareness.

    If a query matches a company that has multiple document versions,
    ensure we retrieve chunks from ALL versions — not just the top-ranked one.
    This is what makes version comparison queries work.
    """
    if top_k is None:
        top_k = TOP_K

    query_embedding = get_embedding(query)
    db = get_client()

    # Initial broad retrieval
    results = search_chunks(db, query_embedding, top_k=top_k * 2, company=company)

    if not results:
        return []

    # Find which companies are represented and which have multiple versions
    docs = get_all_documents(db)
    company_versions = {}
    for doc in docs:
        company_versions.setdefault(doc["company"], set()).add(doc["version_label"])

    # For companies with multiple versions, ensure we have chunks from each version
    # that appears in our results
    top_companies = set(r["company"] for r in results[:top_k])

    final_results = list(results[:top_k])
    seen_chunk_ids = {r["chunk_id"] for r in final_results}

    for comp in top_companies:
        if len(company_versions.get(comp, [])) < 2:
            continue  # Only one version, nothing to balance

        # Check which versions are in our top results
        versions_in_results = set(r["version_label"] for r in final_results if r["company"] == comp)
        missing_versions = company_versions[comp] - versions_in_results

        if not missing_versions:
            continue  # All versions represented

        # Add best-scoring chunks from missing versions
        for r in results:
            if (r["company"] == comp and
                r["version_label"] in missing_versions and
                r["chunk_id"] not in seen_chunk_ids):
                final_results.append(r)
                seen_chunk_ids.add(r["chunk_id"])
                missing_versions.discard(r["version_label"])
                if not missing_versions:
                    break

    # Re-sort by similarity
    final_results.sort(key=lambda x: x["similarity"], reverse=True)
    return final_results[:top_k + 4]  # Allow slightly more to include version balance
