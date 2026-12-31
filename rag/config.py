"""Every knob in one place, so later experiments have one file to vary."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOOK = ROOT / "data" / "book.pdf"
INDEX_DIR = ROOT / "data" / "index"
WEB_DIST = ROOT / "web" / "dist"

# The embedding model reads at most 256 tokens and silently ignores the rest.
MAX_CHUNK_TOKENS = 230
TOP_K = 8
CANDIDATES = 20  # how deep each retriever looks before the two lists are merged
RRF_K = 60  # merging: lower favours each list's top results, higher favours agreement

MODEL = os.environ.get("RAG_MODEL", "claude-opus-5-6")
EFFORT = os.environ.get("RAG_EFFORT", "low")
