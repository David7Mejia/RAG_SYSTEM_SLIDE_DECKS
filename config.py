# Configure API's, models and other settings here
import os
from dotenv import load_dotenv

load_dotenv()

# --- API KEYS ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

# --- MODEL CONFIG ---
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536
VISION_MODEL = 'gpt-4o'
GENERATION_MODEL = 'gpt-4o'

# --- INGESTION CONFIG ---
RASTERIZE_DPI = 150          # Resolution for page images
SPARSE_TEXT_THRESHOLD = 200  # Characters — below this, use vision model
VISION_ALL_PAGES = False     # Set True to vision-extract every page ($6-8)

# --- RETRIEVAL CONFIG ---
TOP_K = 15                   # Number of chunks to retrieve
SIMILARITY_THRESHOLD = 0.15   # Minimum cosine similarity

# --- PATHS ---
PDF_DIR = "data/pdfs"
PAGES_DIR = "data/pages"
EXTRACTIONS_DIR = "data/extractions"
CHUNKS_DIR = "data/chunks"
