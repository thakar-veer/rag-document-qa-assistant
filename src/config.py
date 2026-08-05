
"""Central configuration for the RAG Document Q&A Assistant.

Every tunable parameter lives here so the rest of the codebase stays
free of magic numbers and scattered environment-variable lookups.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Paths -------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "sample_data"
INDEX_DIR = BASE_DIR / "faiss_index"

# --- Chunking -------------------------------------------------------------
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# --- Retrieval -------------------------------------------------------------
TOP_K = 4
MAX_QUERY_REWRITES = 1  # how many times the graph may rewrite the query and retry

# --- Embeddings -------------------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --- LLM provider -------------------------------------------------------------
# One of: "openai", "anthropic", "local"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "local")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5")

LOCAL_MODEL = os.getenv("LOCAL_MODEL", "google/flan-t5-base")
