"""PDF content extraction — text, tables, and visual chart analysis."""

import os
import re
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
    """Extract text from each page using PyMuPDF."""
    doc = fitz.open(pdf_path)
    pages = []
    for i in range(len(doc)):
        page = doc[i]
        text = page.get_text("text")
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
    """Extract tables from each page using pdfplumber."""
    tables_by_page = {}
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                tables = page.extract_tables()
                if tables:
                    valid_tables = []
                    for table in tables:
                        if len(table) >= 2 and len(table[0]) >= 2:
                            valid_tables.append(table)
                    if valid_tables:
                        tables_by_page[i + 1] = valid_tables
    except Exception as e:
        print(f"  pdfplumber warning: {e}")
    return tables_by_page


def format_table(table: list[list]) -> str:
    """Convert a pdfplumber table to pipe-separated text."""
    rows = []
    for row in table:
        cells = [str(cell).strip() if cell else "" for cell in row]
        rows.append(" | ".join(cells))
    return "\n".join(rows)


# ──────────────────────────────────────────────
# STEP 3: Vision model for chart-heavy pages
# ──────────────────────────────────────────────

def rasterize_page(pdf_path: str, page_num: int, output_dir: str) -> str:
    """Convert a single PDF page to a JPEG image."""
    os.makedirs(output_dir, exist_ok=True)
    doc = fitz.open(pdf_path)
    page = doc[page_num - 1]
    pix = page.get_pixmap(dpi=RASTERIZE_DPI)
    img_filename = f"page_{page_num:03d}.jpg"
    img_path = os.path.join(output_dir, img_filename)
    pix.save(img_path)
    doc.close()
    return img_path


def describe_page_with_vision(image_path: str) -> str:
    """Send a page image to GPT-4o and get a comprehensive text description."""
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
                    "detail": "high"
                }}
            ]
        }],
        temperature=0.0,
        max_tokens=2000
    )
    return response.choices[0].message.content


# ──────────────────────────────────────────────
# STEP 4: KPI enrichment
# ──────────────────────────────────────────────
# Cover-style KPI slides ('5,000+ Customers / 231,000+ Cross Connects')
# embed poorly — they're numbers without prose. Prepend a descriptive
# paragraph so semantic search can actually find these pages.

def enrich_kpi_chunk(chunk: dict, company: str, doc_date: str) -> dict:
    """Enrich KPI-heavy chunks with descriptive prose for better retrieval.

    Cover KPI slides have many short lines with numbers and almost no prose.
    We detect them by structural signal (page position + number density)
    and prepend a full-sentence description that includes company + date
    + the raw KPI text itself.
    """
    text = chunk["content_text"]
    page_num = chunk.get("page_number", 999)
    lines = [l.strip() for l in text.split("\n") if l.strip()]

    if len(lines) < 3:
        return chunk

    # Detect "KPI-heavy" pages with multiple signals
    short_lines = sum(1 for l in lines if len(l) < 30)
    lines_with_numbers = sum(1 for l in lines if any(c.isdigit() for c in l))
    short_ratio = short_lines / len(lines)
    number_ratio = lines_with_numbers / len(lines)

    # Cover KPI pages: usually first 5 pages, lots of short number-lines
    is_cover_kpi = (page_num <= 5 and short_ratio > 0.4 and number_ratio > 0.25)

    # Later KPI-dense pages (metrics/results slides)
    is_later_kpi = (short_ratio > 0.55 and number_ratio > 0.35)

    if not (is_cover_kpi or is_later_kpi):
        return chunk

    # Extract number-label pairs to include explicitly in the preamble
    pairs = []
    for i, line in enumerate(lines):
        if any(c.isdigit() for c in line) and len(line) < 20 and i + 1 < len(lines):
            next_line = lines[i + 1]
            if 2 < len(next_line) < 50 and not any(c.isdigit() for c in next_line):
                pairs.append(f"{line} {next_line}")

    preamble_type = "company overview KPI summary" if is_cover_kpi else "KPI metrics slide"

    preamble = (
        f"This is a {preamble_type} from {company}'s {doc_date} investor presentation, "
        f"page {page_num}. It shows key performance indicators and company metrics. "
    )

    if pairs:
        preamble += f"The key metrics shown on this slide are: {'; '.join(pairs[:12])}. "

    preamble += (
        f"This slide contains summary statistics including customer count, "
        f"cross connects, metros, data centers, equity market capitalization, "
        f"enterprise value, credit ratings, dividend yield, annualized revenue, "
        f"square feet, and other company KPI figures for {company}.\n\n"
    )

    chunk["content_text"] = preamble + text
    return chunk

# ──────────────────────────────────────────────
# STEP 5: Main extraction pipeline
# ──────────────────────────────────────────────

def extract_document(pdf_path: str, doc_id: str) -> list[dict]:
    """Full extraction pipeline for a single PDF."""
    filename = os.path.basename(pdf_path)
    print(f"\n{'='*60}")
    print(f"Processing: {filename}")

    print("  Extracting text...")
    text_pages = extract_text_per_page(pdf_path)
    print(f"  Got text from {len(text_pages)} pages")

    print("  Extracting tables...")
    table_pages = extract_tables_per_page(pdf_path)
    print(f"  Found tables on {len(table_pages)} pages")

    pages_dir = os.path.join(PAGES_DIR, doc_id)
    extractions_dir = os.path.join(EXTRACTIONS_DIR, doc_id)
    os.makedirs(extractions_dir, exist_ok=True)

    vision_results = {}
    for page_info in text_pages:
        pg = page_info["page"]
        needs_vision = VISION_ALL_PAGES or page_info["char_count"] < SPARSE_TEXT_THRESHOLD

        if needs_vision:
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
                with open(cache_path, "w") as f:
                    f.write(description)

    chunks = []
    for page_info in text_pages:
        pg = page_info["page"]
        parts = []

        if page_info["text"]:
            parts.append(page_info["text"])

        if pg in table_pages:
            for table in table_pages[pg]:
                parts.append("\n[Table]\n" + format_table(table))

        vision_is_primary = False
        if pg in vision_results:
            if page_info["char_count"] < SPARSE_TEXT_THRESHOLD:
                parts = [vision_results[pg]]
                vision_is_primary = True
            else:
                parts.append("\n[Visual content]\n" + vision_results[pg])

        content = "\n\n".join(parts)

        if not content.strip():
            continue

        slide_title = detect_slide_title(content)

        chunks.append({
            "page_number": pg,
            "slide_title": slide_title,
            "content_text": content,
            "content_type": detect_content_type(content),
            "chart_description": None if vision_is_primary else vision_results.get(pg),
        })

    print(f"  Created {len(chunks)} chunks")
    return chunks


def detect_slide_title(text: str) -> str:
    """Extract the slide title from page text."""
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.isdigit():
            continue
        if len(line) < 5:
            continue
        if line.startswith("(") or line.startswith("Source:"):
            continue
        return line[:120]
    return "Untitled"


def detect_content_type(text: str) -> str:
    """Classify what kind of content this chunk contains."""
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
# STEP 6: Document metadata — override dict + multi-signal LLM
# ──────────────────────────────────────────────

METADATA_OVERRIDES: dict[str, dict] = {
    "BXP-Morning-Session-Deck-web.pdf": {
        "company": "BXP",
        "doc_type": "investor_presentation",
        "doc_date": "2025 Investor Day",
        "version_label": "morning_session_2025",
    },
    "BXP-Q4-2025-Investor-Presentation-with-Appendix-3.20.2026.pdf": {
        "company": "BXP",
        "doc_type": "investor_presentation",
        "doc_date": "Q4 2025",
        "version_label": "q4_2025",
    },
    "Digital_Realty_Investor_Presentation_December_2025.pdf": {
        "company": "Digital Realty",
        "doc_type": "investor_presentation",
        "doc_date": "December 2025",
        "version_label": "dec_2025",
    },
    "Digital_Realty_Investor_Presentation_March_2026.pdf": {
        "company": "Digital Realty",
        "doc_type": "investor_presentation",
        "doc_date": "March 2026",
        "version_label": "mar_2026",
    },
    "EGP_2026_February_Roadshow_3.1_(Resize).pdf": {
        "company": "EastGroup Properties",
        "doc_type": "roadshow",
        "doc_date": "February 2026",
        "version_label": "feb_2026_roadshow",
    },
    "PSA-Company-Update-Mar-26-vF.pdf": {
        "company": "Public Storage",
        "doc_type": "company_update",
        "doc_date": "March 2026",
        "version_label": "company_update_mar_2026",
    },
    "PSA-Merger-Presentation-vF.pdf": {
        "company": "Public Storage",
        "doc_type": "merger_presentation",
        "doc_date": "2026",
        "version_label": "merger_2026",
    },
    "Realty-Incom-q4-2025-investor-presentation.pdf": {
        "company": "Realty Income",
        "doc_type": "investor_presentation",
        "doc_date": "Q4 2025",
        "version_label": "q4_2025",
    },
    "Simon-The-Impact-of-Brick-and-Mortar-Shopping.pdf": {
        "company": "Simon Property Group",
        "doc_type": "impact_report",
        "doc_date": "unknown",
        "version_label": "brick_and_mortar_impact",
    },
    "VICI-Investor-Presentation-Mar-26_.pdf": {
        "company": "VICI Properties",
        "doc_type": "investor_presentation",
        "doc_date": "March 2026",
        "version_label": "mar_2026",
    },
}


_URL_RE = re.compile(r"https?://[^\s)]+|(?:www\.)?[a-zA-Z0-9][a-zA-Z0-9-]{1,}\.(?:com|net|org|io)\b")
_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_TICKER_RE = re.compile(r"\b(?:NYSE|NASDAQ|NYSE American|TSX|LSE)\s*[:\-]?\s*([A-Z]{1,5})\b")


def _extract_pdf_xmp(doc: fitz.Document) -> dict:
    """Pull the PDF's embedded document properties."""
    info = doc.metadata or {}
    return {
        "title": (info.get("title") or "").strip(),
        "author": (info.get("author") or "").strip(),
        "subject": (info.get("subject") or "").strip(),
        "keywords": (info.get("keywords") or "").strip(),
    }


def _extract_footer_samples(doc: fitz.Document, sample_pages: int = 5) -> list[str]:
    """Pull bottom-of-page text from a sample of evenly-spaced pages."""
    n = len(doc)
    if n == 0:
        return []

    stride = max(1, n // sample_pages)
    page_indices = list(range(0, n, stride))[:sample_pages]

    footers: list[str] = []
    for i in page_indices:
        page = doc[i]
        rect = page.rect
        footer_rect = fitz.Rect(0, rect.height * 0.88, rect.width, rect.height)
        text = page.get_text("text", clip=footer_rect).strip()
        if text:
            footers.append(text)
    return footers


def _collect_signals(pdf_path: str) -> dict:
    """Collect multi-page text + regex-extracted signals from a PDF."""
    doc = fitz.open(pdf_path)
    n_pages = len(doc)

    xmp = _extract_pdf_xmp(doc)

    first_pages_text = ""
    for i in range(min(2, n_pages)):
        first_pages_text += doc[i].get_text("text") + "\n"

    last_page_text = doc[n_pages - 1].get_text("text") if n_pages else ""

    footer_samples = _extract_footer_samples(doc, sample_pages=5)

    doc.close()

    full = (
        first_pages_text + "\n"
        + last_page_text + "\n"
        + "\n".join(footer_samples) + "\n"
        + " ".join(xmp.values())
    )

    urls = sorted(set(_URL_RE.findall(full)))[:10]
    emails = sorted(set(_EMAIL_RE.findall(full)))[:5]
    tickers = sorted(set(_TICKER_RE.findall(full)))[:5]

    return {
        "xmp": xmp,
        "first_pages_text": first_pages_text.strip()[:2000],
        "last_page_text": last_page_text.strip()[:1500],
        "footer_samples": footer_samples,
        "urls": urls,
        "emails": emails,
        "tickers": tickers,
    }


METADATA_PROMPT = """You are extracting metadata for an investor-document RAG system. \
Reconcile the signals below into ONE canonical answer.

Signal reliability (most → least):
  1. TICKER MENTIONS (e.g. "NYSE: BXP") — almost always decisive.
  2. PDF DOCUMENT PROPERTIES (Author, Title, Subject).
  3. EMAIL DOMAINS — "investor.relations@bxp.com" → BXP.
  4. URL DOMAINS — "bxp.com" / "ir.bxp.com" → BXP.
  5. LAST PAGE TEXT — disclaimers, registered legal name, copyright.
  6. FOOTER SAMPLES — recurring "© 2026 BXP, Inc." style copyright.
  7. FIRST PAGES TEXT — cover may be image-only.
  8. FILENAME — last resort.

Return ONLY valid JSON with these exact fields:

{
    "company": "Canonical company name (e.g., 'Digital Realty', 'Public Storage', 'BXP')",
    "doc_type": "One of: investor_presentation, company_update, merger_presentation, roadshow, impact_report, earnings",
    "doc_date": "Document date as stated (e.g., 'March 2026', 'Q4 2025', 'December 2025')",
    "version_label": "Short unique slug, lowercase with underscores (e.g., 'mar_2026', 'q4_2025', 'merger_2026')"
}

Rules:
- Prefer the canonical short name ("BXP", not "Boston Properties, Inc.").
- If signals conflict, trust higher-ranked signals.
- Only return 'unknown' if NO signal yields the field.
- Return ONLY the JSON object, no prose."""


def _llm_extract_metadata(pdf_path: str) -> dict:
    """Multi-signal LLM metadata extraction for unknown PDFs."""
    signals = _collect_signals(pdf_path)
    filename = os.path.basename(pdf_path)

    xmp = signals["xmp"]
    xmp_block = (
        f"  Title:    {xmp['title'] or '(empty)'}\n"
        f"  Author:   {xmp['author'] or '(empty)'}\n"
        f"  Subject:  {xmp['subject'] or '(empty)'}\n"
        f"  Keywords: {xmp['keywords'] or '(empty)'}"
    )

    has_text = bool(
        signals["first_pages_text"]
        or signals["last_page_text"]
        or signals["footer_samples"]
        or any(xmp.values())
    )

    signals_block = (
        f"FILENAME: {filename}\n\n"
        f"TICKER MENTIONS: {signals['tickers'] or 'none'}\n"
        f"URL MENTIONS: {signals['urls'] or 'none'}\n"
        f"EMAIL MENTIONS: {signals['emails'] or 'none'}\n\n"
        f"PDF DOCUMENT PROPERTIES (XMP):\n{xmp_block}\n\n"
        f"FOOTER SAMPLES (bottom 12% of sample pages):\n"
        f"{chr(10).join('  • ' + f for f in signals['footer_samples']) or '  (empty)'}\n\n"
        f"FIRST PAGES TEXT:\n{signals['first_pages_text'] or '(empty)'}\n\n"
        f"LAST PAGE TEXT (disclaimer/corporate info):\n{signals['last_page_text'] or '(empty)'}"
    )

    if has_text:
        messages = [{"role": "user", "content": METADATA_PROMPT + "\n\n" + signals_block}]
    else:
        img_path = rasterize_page(pdf_path, 1, "data/pages/_metadata_temp")
        with open(img_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("utf-8")
        messages = [{"role": "user", "content": [
            {"type": "text", "text": METADATA_PROMPT + "\n\n" + signals_block},
            {"type": "image_url", "image_url": {
                "url": f"data:image/jpeg;base64,{image_b64}",
                "detail": "low"
            }}
        ]}]

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0.0,
        max_tokens=300
    )

    raw = response.choices[0].message.content
    raw = raw.strip().removeprefix("```json").removesuffix("```").strip()

    try:
        meta = json.loads(raw)
        for field in ["company", "doc_type", "doc_date", "version_label"]:
            if field not in meta:
                meta[field] = "unknown"
    except json.JSONDecodeError:
        meta = {
            "company": filename.split("_")[0].split("-")[0],
            "doc_type": "investor_presentation",
            "doc_date": "unknown",
            "version_label": filename.replace(".pdf", "").lower()[:30]
        }
        print(f"  ⚠️  LLM returned bad JSON, using filename fallback: {meta['company']}")

    return meta


def extract_metadata(pdf_path: str) -> dict:
    """Return metadata for a PDF: company, doc_type, doc_date, version_label."""
    filename = os.path.basename(pdf_path)
    if filename in METADATA_OVERRIDES:
        print(f"  Using curated override for {filename}")
        return dict(METADATA_OVERRIDES[filename])

    return _llm_extract_metadata(pdf_path)


if __name__ == "__main__":
    from config import PDF_DIR

    pdfs = sorted(p for p in os.listdir(PDF_DIR) if p.endswith(".pdf"))
    print(f"Verifying metadata for {len(pdfs)} PDFs in {PDF_DIR}\n")

    rows = []
    for f in pdfs:
        meta = extract_metadata(os.path.join(PDF_DIR, f))
        source = "OVERRIDE" if f in METADATA_OVERRIDES else "LLM"
        rows.append((source, f, meta))

    print("\n" + "=" * 80)
    print(f"{'SOURCE':<10} {'FILE':<55} COMPANY")
    print("-" * 80)
    for source, f, meta in rows:
        print(f"{source:<10} {f[:53]:<55} {meta['company']}")
    print("=" * 80)
    unknowns = [f for source, f, meta in rows if meta['company'] == 'unknown']
    if unknowns:
        print(f"\n⚠️  {len(unknowns)} PDF(s) extracted company='unknown' — needs override:")
        for f in unknowns:
            print(f"  - {f}")
    else:
        print("\n✅ Every PDF has a resolved company name.")
