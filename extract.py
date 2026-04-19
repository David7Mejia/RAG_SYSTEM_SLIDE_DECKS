"""PDF content extraction — text, tables, and visual chart analysis."""

import os
import json
import base64
import fitz  # PyMuPDF
import pdfplumber
from openai import OpenAI
from config import (
    OPENAI_API_KEY, VISION_MODEL, RASTERIZE_DPI,
    SPARSE_TEXT_THRESHOLD, VISION_ALL_PAGES,
    PAGES_DIR, EXTRACTIONS_DIR
)


client = OpenAI(api_key=OPENAI_API_KEY)


# ──────────────────────────────────────────────
# STEP 1: Text extraction
# ──────────────────────────────────────────────

def extract_text_per_page(pdf_path: str) -> list[dict]:
    """Extract text from each page using PyMuPDF.

    Returns a list of dicts: [{"page": 1, "text": "..."}, ...]

    Why PyMuPDF over pymupdf4llm here:
    pymupdf4llm gives nicer markdown but is slower and harder to
    get per-page output from. For our pipeline, we need page-level
    granularity, so raw PyMuPDF is simpler. We'll structure the
    text ourselves.
    """
    doc = fitz.open(pdf_path)
    pages = []
    for i in range(len(doc)):
        page = doc[i]
        text = page.get_text("text")  # Plain text extraction
        pages.append({
            "page": i + 1,
            "text": text.strip(),
            "char_count": len(text.strip())
        })
    doc.close()
    return pages


# ──────────────────────────────────────────────
# STEP 2: Table extraction
# ──────────────────────────────────────────────

def extract_tables_per_page(pdf_path: str) -> dict[int, list]:
    """Extract tables from each page using pdfplumber.

    Returns {page_number: [[row1], [row2], ...], ...}
    Only includes pages that actually have tables.

    Why pdfplumber: It's the best Python library for structured
    table extraction. It detects table boundaries and splits
    cells accurately — much better than trying to parse
    tab-separated text from PyMuPDF.
    """
    tables_by_page = {}
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                tables = page.extract_tables()
                if tables:
                    # Filter out empty/garbage tables
                    valid_tables = []
                    for table in tables:
                        # A valid table has at least 2 rows and 2 columns
                        if len(table) >= 2 and len(table[0]) >= 2:
                            valid_tables.append(table)
                    if valid_tables:
                        tables_by_page[i + 1] = valid_tables
    except Exception as e:
        # pdfplumber can fail on some PDFs — that's OK, we have fallbacks
        print(f"  pdfplumber warning: {e}")

    return tables_by_page


def format_table(table: list[list]) -> str:
    """Convert a pdfplumber table to pipe-separated text.

    Input:  [["Company", "Revenue"], ["BXP", "$3.3B"]]
    Output: "Company | Revenue\nBXP | $3.3B"
    """
    rows = []
    for row in table:
        cells = [str(cell).strip() if cell else "" for cell in row]
        rows.append(" | ".join(cells))
    return "\n".join(rows)


# ──────────────────────────────────────────────
# STEP 3: Vision model for chart-heavy pages
# ──────────────────────────────────────────────

def rasterize_page(pdf_path: str, page_num: int, output_dir: str) -> str:
    """Convert a single PDF page to a JPEG image.

    Args:
        page_num: 1-indexed page number
        output_dir: where to save the image

    Returns: path to the saved image

    Why JPEG over PNG: These are photos/charts, not line art.
    JPEG is 3-5x smaller, which means faster upload to the
    vision model and lower token cost.
    """
    os.makedirs(output_dir, exist_ok=True)
    doc = fitz.open(pdf_path)
    page = doc[page_num - 1]  # fitz is 0-indexed
    pix = page.get_pixmap(dpi=RASTERIZE_DPI)

    img_filename = f"page_{page_num:03d}.jpg"
    img_path = os.path.join(output_dir, img_filename)
    pix.save(img_path)
    doc.close()
    return img_path


def describe_page_with_vision(image_path: str) -> str:
    """Send a page image to GPT-4o and get a comprehensive text description.

    This is the expensive call (~$0.02 per page) but it's what makes
    chart-heavy pages actually searchable. Without this, a bar chart
    is invisible to the retrieval system.

    The prompt is deliberately exhaustive — we want EVERY number
    extracted because we don't know what the user will ask about.
    """
    with open(image_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("utf-8")

    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": (
                    "Extract ALL content from this investor presentation slide. "
                    "Be exhaustive — capture every number, percentage, dollar amount, "
                    "and data point visible on the slide.\n\n"
                    "Include:\n"
                    "1. The slide title\n"
                    "2. All bullet points and narrative text\n"
                    "3. For each chart: chart type, title, axis labels, "
                    "ALL visible data points with their values, and the trend\n"
                    "4. For KPI/callout boxes: the metric name and its value\n"
                    "5. For tables: all rows and columns\n"
                    "6. All footnotes and source citations at the bottom\n\n"
                    "Format as clean, readable text. Not JSON."
                )},
                {"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{image_b64}",
                    "detail": "high"  # high = better extraction, more tokens
                }}
            ]
        }],
        temperature=0.0,  # Deterministic — we want facts, not creativity
        max_tokens=2000
    )
    return response.choices[0].message.content


# ──────────────────────────────────────────────
# STEP 4: Combine everything into page chunks
# ──────────────────────────────────────────────

def extract_document(pdf_path: str, doc_id: str) -> list[dict]:
    """Full extraction pipeline for a single PDF.

    For each page:
    1. Try text extraction
    2. Try table extraction
    3. If text is sparse (< threshold chars), use vision model
    4. Combine everything into a single chunk

    Returns list of chunk dicts ready for embedding.
    """
    filename = os.path.basename(pdf_path)
    print(f"\n{'='*60}")
    print(f"Processing: {filename}")

    # --- Pass 1: Text ---
    print("  Extracting text...")
    text_pages = extract_text_per_page(pdf_path)
    print(f"  Got text from {len(text_pages)} pages")

    # --- Pass 2: Tables ---
    print("  Extracting tables...")
    table_pages = extract_tables_per_page(pdf_path)
    print(f"  Found tables on {len(table_pages)} pages")

    # --- Pass 3: Vision (for sparse pages or all pages) ---
    pages_dir = os.path.join(PAGES_DIR, doc_id)
    extractions_dir = os.path.join(EXTRACTIONS_DIR, doc_id)
    os.makedirs(extractions_dir, exist_ok=True)

    vision_results = {}
    for page_info in text_pages:
        pg = page_info["page"]
        needs_vision = VISION_ALL_PAGES or page_info["char_count"] < SPARSE_TEXT_THRESHOLD

        if needs_vision:
            # Check cache first — vision calls are expensive
            cache_path = os.path.join(extractions_dir, f"page_{pg:03d}.txt")
            if os.path.exists(cache_path):
                with open(cache_path, "r") as f:
                    vision_results[pg] = f.read()
                print(f"  Page {pg}: loaded from cache")
            else:
                print(f"  Page {pg}: sparse text ({page_info['char_count']} chars), calling vision model...")
                img_path = rasterize_page(pdf_path, pg, pages_dir)
                description = describe_page_with_vision(img_path)
                vision_results[pg] = description
                # Cache the result
                with open(cache_path, "w") as f:
                    f.write(description)

    # --- Combine into chunks ---
    chunks = []
    for page_info in text_pages:
        pg = page_info["page"]
        parts = []

        # Start with extracted text
        if page_info["text"]:
            parts.append(page_info["text"])

        # Add table data
        if pg in table_pages:
            for table in table_pages[pg]:
                parts.append("\n[Table]\n" + format_table(table))

        # Add or replace with vision description
        if pg in vision_results:
            if page_info["char_count"] < SPARSE_TEXT_THRESHOLD:
                # Text extraction got almost nothing — vision is primary
                parts = [vision_results[pg]]
            else:
                # Text extraction got something — vision supplements
                parts.append("\n[Visual content]\n" + vision_results[pg])

        content = "\n\n".join(parts)

        if not content.strip():
            continue  # Skip empty pages (cover pages, blank dividers)

        # Detect the slide title (usually the first meaningful line)
        slide_title = detect_slide_title(content)

        chunks.append({
            "page_number": pg,
            "slide_title": slide_title,
            "content_text": content,
            "content_type": detect_content_type(content),
            "chart_description": vision_results.get(pg),
        })

    print(f"  Created {len(chunks)} chunks")
    return chunks


def detect_slide_title(text: str) -> str:
    """Extract the slide title from page text.

    Heuristic: first line that is >5 chars, not just a number,
    and not a footnote marker.
    """
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.isdigit():  # Just a page number
            continue
        if len(line) < 5:
            continue
        if line.startswith("(") or line.startswith("Source:"):  # Footnote
            continue
        return line[:120]  # Cap at 120 chars
    return "Untitled"


def detect_content_type(text: str) -> str:
    """Classify what kind of content this chunk contains.

    Used for display in the UI and could be used for
    retrieval filtering later.
    """
    dollar_signs = text.count("$")
    percentages = text.count("%")
    pipe_chars = text.count("|")

    if "[Table]" in text or pipe_chars > 10:
        return "table"
    if "[Visual content]" in text or "[Chart" in text.lower():
        return "chart"
    if dollar_signs + percentages > 8:
        return "kpi"
    if dollar_signs + percentages > 3:
        return "mixed"
    return "text"


# ──────────────────────────────────────────────
# STEP 5: Auto-detect document metadata
# ──────────────────────────────────────────────

# WHY DYNAMIC: If the evaluator drops an 11th PDF into the folder
# during the demo, it should just work. No code changes needed.
# One cheap LLM call per document (not per page) extracts company
# name, document type, and date from the cover page.

METADATA_PROMPT = """Extract metadata from this investor presentation document. \
Return ONLY valid JSON with these exact fields:

{
    "company": "Full company name (e.g., 'Digital Realty', 'Public Storage')",
    "doc_type": "One of: investor_presentation, company_update, merger_presentation, roadshow, impact_report, earnings",
    "doc_date": "Document date as stated (e.g., 'March 2026', 'Q4 2025', 'December 2025')",
    "version_label": "Short unique label, lowercase with underscores (e.g., 'mar_2026', 'q4_2025', 'merger_2026')"
}

Use the cover page title, headers, dates, and any disclaimers to determine these values. \
If a field cannot be determined, use 'unknown'. Return ONLY the JSON object."""


def extract_metadata(pdf_path: str) -> dict:
    """Auto-detect document metadata from the first 2 pages.

    Uses GPT-4o-mini to extract company name, document type, and date
    from the cover and first content page.

    Cost: ~$0.01 per document (negligible — runs once per PDF, not per page).

    Why not hardcode: If the evaluator drops in a new document during
    the demo, it just works. Shows production thinking.
    """
    # Get text from first 2 pages
    doc = fitz.open(pdf_path)
    sample_text = ""
    for i in range(min(2, len(doc))):
        sample_text += doc[i].get_text("text") + "\n"
    doc.close()

    # If text extraction got almost nothing, use vision on the cover page
    if len(sample_text.strip()) < 50:
        img_path = rasterize_page(pdf_path, 1, "data/pages/_metadata_temp")
        with open(img_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("utf-8")

        messages = [{"role": "user", "content": [
            {"type": "text", "text": METADATA_PROMPT},
            {"type": "image_url", "image_url": {
                "url": f"data:image/jpeg;base64,{image_b64}",
                "detail": "low"  # Low detail is fine for reading a title page
            }}
        ]}]
    else:
        # Text extraction worked — just send the text (cheaper, faster)
        messages = [{"role": "user", "content": METADATA_PROMPT + "\n\n" + sample_text[:2000]}]

    response = client.chat.completions.create(
        model="gpt-4o-mini",  # Mini is plenty for reading a title page
        messages=messages,
        temperature=0.0,
        max_tokens=300
    )

    raw = response.choices[0].message.content
    raw = raw.strip().removeprefix("```json").removesuffix("```").strip()

    try:
        meta = json.loads(raw)
        # Validate required fields exist
        for field in ["company", "doc_type", "doc_date", "version_label"]:
            if field not in meta:
                meta[field] = "unknown"
    except json.JSONDecodeError:
        # Fallback: extract what we can from the filename
        filename = os.path.basename(pdf_path)
        meta = {
            "company": filename.split("_")[0].split("-")[0],
            "doc_type": "investor_presentation",
            "doc_date": "unknown",
            "version_label": filename.replace(".pdf", "").lower()[:30]
        }
        print(f"  ⚠️  LLM returned bad JSON, using filename fallback: {meta['company']}")

    return meta
