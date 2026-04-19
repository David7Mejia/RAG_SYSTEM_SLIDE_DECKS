"""Text embedding using OpenAI's API."""

from openai import OpenAI
from config import OPENAI_API_KEY, EMBEDDING_MODEL

client = OpenAI(api_key=OPENAI_API_KEY)


def get_embedding(text: str) -> list[float]:
    """Embed a single text string.

    Returns a list of 1536 floats (for text-embedding-3-small).

    Note: OpenAI truncates input to 8191 tokens. Our page chunks
    are typically 500-2000 tokens, so we're well within limits.
    """
    # Clean the text — newlines and excess whitespace hurt embedding quality
    text = text.replace("\n", " ").strip()

    if not text:
        # Return zero vector for empty text (shouldn't happen, but safety net)
        return [0.0] * 1536

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding


def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """Embed multiple texts in one API call.

    OpenAI supports batching — one API call for up to ~50 texts.
    This is 5-10x faster than calling one at a time.

    Max batch size is technically 2048 inputs, but keep it reasonable.
    """
    cleaned = [t.replace("\n", " ").strip() for t in texts]

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=cleaned
    )
    # Response comes back in the same order as input
    return [item.embedding for item in response.data]
