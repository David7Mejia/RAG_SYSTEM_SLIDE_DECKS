"""Database connection and helper functions for Supabase"""

from supabase import create_client, Client
from config import SUPABASE_URL, SUPABASE_KEY


def get_client() -> Client:
    """Create and return Supabase Client"""

    return create_client(SUPABASE_URL, SUPABASE_KEY)

def insert_document(client: Client, doc: dict) -> None:
    """Insert a document record. Args doc: dict with keys matching the documents columns"""

    client.table("documents").upsert(doc).execute()

def insert_chunk(client: Client, chunk: dict) -> None:
    """Insert single chunk with its embedding. Args chunk: dict with keys matching the chunks columns, embedding value should be list of floats"""

    client.table("chunks").upsert(chunk).execute()


def insert_chunks_batch(client: Client, chunks: list[dict]) -> None:
    """Insert multiple chunks in a batch """

    batch_size = 50
    for index in range(0, len(chunks), batch_size):
        batch = chunks[index:index + batch_size]
        client.table("chunks").upsert(batch).execute()

def search_chunks(client: Client, query_embedding: list[float], top_k: int = 10, company: str = None) -> list[dict]:
    """Search for similar chunks using cosine similarity. Args query_embedding: list of floats, top_k: number of results to return, company: optional filter by company name"""

    params = {
        "query_embedding": query_embedding,
        "top_k": top_k,
        "match_threshold": 0.3
    }

    if company:
        params["filter_company"] = company

    result = client.rpc("match_chunks", params).execute()
    return result.data

def get_all_documents(client: Client) -> list[dict]:
    """Retrieve all documents from the database"""
    result = client.table("documents").select("*").execute()
    return result.data 
