"""LLM answer generation with citations and conflict handling."""

from openai import OpenAI
from config import OPENAI_API_KEY, GENERATION_MODEL
from prompts import SYSTEM_PROMPT, USER_TEMPLATE


client = OpenAI(api_key=OPENAI_API_KEY)


def format_chunks_for_prompt(chunks: list[dict]) -> str:
    """Format retrieved chunks into a structured context block.

    Each chunk gets labeled with its full metadata so the LLM
    can create proper citations and detect version conflicts.
    """
    formatted = []
    for i, chunk in enumerate(chunks, 1):
        block = (
            f"--- Chunk {i} ---\n"
            f"Company: {chunk['company']}\n"
            f"Document date: {chunk['doc_date']}\n"
            f"Version: {chunk['version_label']}\n"
            f"Page: {chunk['page_number']}\n"
            f"Slide: {chunk.get('slide_title', 'N/A')}\n"
            f"Content type: {chunk.get('content_type', 'text')}\n"
            f"\n{chunk['content_text']}\n"
        )
        # Include vision description if available
        if chunk.get("chart_description"):
            block += f"\nChart analysis: {chunk['chart_description']}\n"

        formatted.append(block)

    return "\n".join(formatted)


def generate_answer(question: str, chunks: list[dict]) -> str:
    """Generate an answer from retrieved chunks.

    The heavy lifting is done by the system prompt — it enforces
    citations, version awareness, and conflict handling.
    """
    if not chunks:
        return ("I couldn't find any relevant information in the documents "
                "to answer this question. Try rephrasing or being more specific "
                "about which company or metric you're asking about.")

    chunks_text = format_chunks_for_prompt(chunks)

    response = client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(
                chunks=chunks_text,
                question=question
            )}
        ],
        temperature=0.1,  # Low temp = more factual, less creative
        max_tokens=2000
    )
    return response.choices[0].message.content
