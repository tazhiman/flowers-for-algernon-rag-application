"""Step 5: question + passages -> a cited answer, streamed.

Each passage is sent as a document with citations enabled. The API then returns,
alongside the text, which passage each claim came from and the exact words cited.
Those quotes are copied from our passages by the API, so they can't be invented.
"""

from collections.abc import Iterator

import anthropic

from rag import config
from rag.retrieve import Hit

SYSTEM = """\
You answer questions about the short story "Flowers for Algernon" by Daniel Keyes \
using only the diary passages provided. They are search results: some may be irrelevant, \
and they are never the whole story.

Answer in plain prose, usually two to four sentences, and cite the passages you rely on. \
If the passages don't contain the answer, say so and stop; don't fill the gap from memory, \
even if you know the book. The "Afterword" is an essay about the author, not part of the story. \
Charlie misspells words early and late in the story, so read past the spelling. The text was \
scanned, so ignore stray characters.\
"""


def documents(hits: list[Hit]) -> list[dict]:
    return [
        {
            "type": "document",
            "title": f"{hit.chunk.label}, page {hit.chunk.page}",
            "source": {"type": "text", "media_type": "text/plain", "data": hit.chunk.text},
            "citations": {"enabled": True},
        }
        for hit in hits
    ]


def answer(client: anthropic.Anthropic, question: str, hits: list[Hit]) -> Iterator[dict]:
    """Yield {"type": "text"}, {"type": "cite"}, then one {"type": "done"} or {"type": "error"}."""
    try:
        with client.beta.messages.stream(
            model=config.MODEL,
            max_tokens=16000,
            system=SYSTEM,
            output_config={"effort": config.EFFORT},
            messages=[
                {
                    "role": "user",
                    "content": [*documents(hits), {"type": "text", "text": question}],
                }
            ],
            # If a safety filter declines by mistake, the API retries on another model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            cited: set[int] = set()  # passages already marked in the current text block
            for event in stream:
                if event.type == "content_block_start":
                    cited = set()
                elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                    yield {"type": "text", "text": event.delta.text}
                elif event.type == "content_block_stop" and event.content_block.type == "text":
                    for citation in event.content_block.citations or []:
                        n = citation.document_index
                        if n not in cited:
                            cited.add(n)
                            yield {"type": "cite", "passage": n, "quote": citation.cited_text}
            message = stream.get_final_message()
    except TypeError as error:
        # The SDK raises a bare TypeError when it finds no credentials at all.
        if "authentication" not in str(error).lower():
            raise
        yield error_event("No API key found. Add ANTHROPIC_API_KEY to .env and restart the server.")
    except anthropic.AuthenticationError:
        yield error_event("The API key was rejected. Check ANTHROPIC_API_KEY in .env.")
    except anthropic.RateLimitError:
        yield error_event("Rate limit reached. Wait a minute, then ask again.")
    except anthropic.APIStatusError as error:
        yield error_event(f"The Claude API returned an error: {error.message}")
    except anthropic.APIConnectionError:
        yield error_event("Couldn't reach the Claude API. Check your internet connection.")
    else:
        if message.stop_reason == "refusal":
            yield error_event("Claude declined to answer this question. Try rephrasing it.")
        elif message.stop_reason == "max_tokens":
            yield error_event("The answer was cut off because it got too long.")
        else:
            yield {
                "type": "done",
                "model": message.model,
                "input_tokens": message.usage.input_tokens,
                "output_tokens": message.usage.output_tokens,
            }


def error_event(message: str) -> dict:
    return {"type": "error", "message": message}
