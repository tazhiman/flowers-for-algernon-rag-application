"""The web server. Run: uvicorn rag.api:app"""

import json
from contextlib import asynccontextmanager

import anthropic
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag import config
from rag.chunk import Chunk
from rag.generate import answer
from rag.retrieve import Hit, Mode, Retriever


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.retriever = Retriever()
    app.state.claude = anthropic.Anthropic()
    yield


app = FastAPI(title="Flowers for Algernon RAG", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    mode: Mode = "both"


def passage(chunk: Chunk) -> dict:
    return {
        "id": chunk.id,
        "entry_id": chunk.entry_id,
        "label": chunk.label,
        "page": chunk.page,
        "text": chunk.text,
    }


def ranked_passage(hit: Hit) -> dict:
    return passage(hit.chunk) | {
        "meaning_rank": hit.meaning_rank,
        "keyword_rank": hit.keyword_rank,
    }


@app.get("/api/entries")
def entries() -> list[dict]:
    """Every diary entry in story order, for the timeline."""
    result: dict[str, dict] = {}
    for chunk in app.state.retriever.chunks:
        entry = result.setdefault(
            chunk.entry_id, {"id": chunk.entry_id, "label": chunk.label, "words": 0}
        )
        entry["words"] += len(chunk.text.split())
    return list(result.values())


@app.get("/api/entries/{entry_id}")
def entry(entry_id: str) -> list[dict]:
    found = [passage(c) for c in app.state.retriever.chunks if c.entry_id == entry_id]
    if not found:
        raise HTTPException(404, "No such entry")
    return found


@app.post("/api/ask")
def ask(body: Question) -> StreamingResponse:
    """Stream one JSON object per line: the passages first, then the answer as it is written."""

    def events():
        hits = app.state.retriever.search(body.question, body.mode)
        yield {"type": "passages", "passages": [ranked_passage(h) for h in hits]}
        if hits:
            yield from answer(app.state.claude, body.question, hits)
        else:
            yield {"type": "error", "message": "No passage shares a word with that question."}

    lines = (json.dumps(event) + "\n" for event in events())
    return StreamingResponse(lines, media_type="application/x-ndjson")


if config.WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=config.WEB_DIST, html=True))
