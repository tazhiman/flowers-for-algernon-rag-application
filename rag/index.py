"""Step 3: chunks -> vectors, stored in Chroma. Run: python -m rag.index"""

from functools import cache

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from tokenizers import Tokenizer

from rag import config
from rag.chunk import Chunk, chunk_entry
from rag.extract import extract_entries

COLLECTION = "book"
SETTINGS = Settings(anonymized_telemetry=False)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@cache
def embedder() -> ONNXMiniLM_L6_V2:
    """all-MiniLM-L6-v2: 384 dimensions, runs on CPU, downloaded once (80 MB)."""
    return ONNXMiniLM_L6_V2()


def token_counter():
    """Count tokens as the embedding model does, but without its 256-token cut-off."""
    model = embedder()
    model(["warm up"])  # triggers the download on first use
    tokenizer = Tokenizer.from_str(model.tokenizer.to_str())
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return lambda text: len(tokenizer.encode(text).ids)


def client():
    return chromadb.PersistentClient(path=str(config.INDEX_DIR), settings=SETTINGS)


def build(db, max_chunk_tokens: int = config.MAX_CHUNK_TOKENS) -> list[Chunk]:
    entries = extract_entries(config.BOOK)
    count = token_counter()
    chunks = [c for e in entries for c in chunk_entry(e, max_chunk_tokens, count)]

    if COLLECTION in [c.name for c in db.list_collections()]:
        db.delete_collection(COLLECTION)
    collection = db.create_collection(
        COLLECTION,
        embedding_function=embedder(),
        configuration={"hnsw": {"space": "cosine"}},
        # Stored with the index, so experiments record how it was really built
        # even if config.py has changed since.
        metadata={"max_chunk_tokens": max_chunk_tokens, "embedding_model": EMBEDDING_MODEL},
    )
    collection.add(
        ids=[c.id for c in chunks],
        embeddings=embedder()([c.embedded_text for c in chunks]),
        documents=[c.text for c in chunks],
        metadatas=[
            {"order": n, "entry_id": c.entry_id, "label": c.label, "report": c.report, "page": c.page}
            for n, c in enumerate(chunks)
        ],
    )
    return chunks


def load(db):
    """Return the Chroma collection and every chunk, in story order."""
    if COLLECTION not in [c.name for c in db.list_collections()]:
        raise RuntimeError("No index found. Build it first: uv run python -m rag.index")
    collection = db.get_collection(COLLECTION, embedding_function=embedder())
    rows = collection.get(include=["documents", "metadatas"])
    ordered = sorted(
        zip(rows["ids"], rows["documents"], rows["metadatas"], strict=True),
        key=lambda row: row[2]["order"],
    )
    chunks = [
        Chunk(id, m["entry_id"], m["label"], m["report"], m["page"], text) for id, text, m in ordered
    ]
    return collection, chunks


if __name__ == "__main__":
    print(f"Indexed {len(build(client()))} chunks into {config.INDEX_DIR}")
