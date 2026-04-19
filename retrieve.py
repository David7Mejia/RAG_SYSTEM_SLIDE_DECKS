"""Retrieval layer — find relevant chunks for a given question."""

from db import get_client, search_chunks
from embed import get_embedding
from config import TOP_K


def retrieve(query: str, top_k: int = None, company: str = None) -> list[dict]:
    """Main retrieval function.

    1. Embed the user's question
    2. Search for similar chunks in the database
    3. Return ranked results with metadata

    Args:
        query: the user's natural language question
        top_k: how many chunks to return (default from config)
        company: optional company filter (e.g., "Digital Realty")

    Returns: list of chunk dicts sorted by similarity (highest first)
    """
    if top_k is None:
        top_k = TOP_K

    # Step 1: Embed the question
    # The same embedding model used for indexing MUST be used for querying.
    # Mixing models (e.g., indexing with text-embedding-3-small but querying
    # with text-embedding-3-large) produces garbage results because the
    # vector spaces don't align.
    query_embedding = get_embedding(query)

    # Step 2: Search
    db = get_client()
    results = search_chunks(db, query_embedding, top_k, company)

    return results
