import json

import anthropic
import httpx2
import pytest

from evals import tracking
from evals.run import score
from rag import config
from rag.chunk import Chunk, chunk_entry
from rag.extract import Entry, Paragraph, extract_entries, fix_ocr
from rag.generate import answer
from rag.retrieve import BM25, Hit, fuse


def words(text):
    return len(text.split())


def test_ocr_fixes_leave_charlies_spelling_alone():
    assert fix_ocr("1m going to lern and 1 dont care") == "Im going to lern and I dont care"
    assert fix_ocr("the operashun dint hurt") == "the operashun dint hurt"


def test_chunks_respect_limit_and_keep_all_text():
    paragraphs = [Paragraph(f"Sentence {n} has five words. " * 6, 1) for n in range(8)]
    chunks = chunk_entry(Entry("x", "April 1", "9", paragraphs), 50, words)
    assert all(words(c.embedded_text) <= 50 for c in chunks)
    assert all(any(f"Sentence {n} " in c.text for c in chunks) for n in range(8))


def test_bm25_prefers_the_document_with_the_rare_word():
    scores = BM25(["the mouse ran", "the cat ran", "the dog ran"]).scores("the mouse")
    assert scores[0] == max(scores)


def test_fusion_rewards_agreement():
    assert fuse(["a", "b", "c"], ["d", "b", "e"])[0] == "b"


@pytest.mark.skipif(not config.BOOK.exists(), reason="needs data/book.pdf")
def test_every_diary_entry_is_found_in_order():
    ids = [e.id for e in extract_entries(config.BOOK)]
    assert len(ids) == 53
    assert ids[:-1] == sorted(set(ids[:-1]))
    assert (ids[0], ids[-2], ids[-1]) == ("03-05", "07-28", "afterword")


def test_score():
    metrics = score([1, 4, None, 10])
    assert (metrics["hit_at_1"], metrics["hit_at_5"], metrics["hit_at_8"]) == (0.25, 0.5, 0.5)
    assert metrics["mrr"] == pytest.approx((1 + 1 / 4 + 1 / 10) / 4)


def test_run_is_recorded_in_mlflow(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    tracking.connect()
    rows = [{"question": "Who?", "wanted": "03-05", "rank": "1"}]
    params = {"mode": "both", "max_chunk_tokens": 230}
    tracking.log_run(params, {"mrr": 1.0}, rows, b"questions", "why")
    [run] = tracking.mlflow.search_runs(experiment_names=["retrieval"], output_format="list")
    assert run.data.metrics == {"mrr": 1.0}
    assert run.data.params["max_chunk_tokens"] == "230"
    assert list((tmp_path / "mlruns").rglob("per_question.json"))


def fake_claude(events, seen):
    """A real SDK client whose network layer replays canned server events."""

    def respond(request):
        seen.append(json.loads(request.content))
        body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=body)

    http_client = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(respond))
    return anthropic.Anthropic(api_key="test", http_client=http_client)


def stream_events(stop_reason):
    cite = {
        "type": "char_location", "cited_text": "a mouse", "document_index": 0,
        "document_title": None, "start_char_index": 0, "end_char_index": 7,
    }
    return [
        {"type": "message_start", "message": {
            "id": "m", "type": "message", "role": "assistant", "model": "test", "content": [],
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 0}}},
        {"type": "content_block_start", "index": 0,
         "content_block": {"type": "text", "text": "", "citations": []}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "text_delta", "text": "Algernon is a mouse."}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "citations_delta", "citation": cite}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
         "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    ]


HITS = [Hit(Chunk("a#1", "a", "March 7", "3", 286, "a mouse"), 1, 1)]


def test_answer_streams_text_then_citation():
    seen = []
    events = list(answer(fake_claude(stream_events("end_turn"), seen), "Who?", HITS))
    assert events[0] == {"type": "text", "text": "Algernon is a mouse."}
    assert events[1] == {"type": "cite", "passage": 0, "quote": "a mouse"}
    assert events[2]["type"] == "done"
    document, question = seen[0]["messages"][0]["content"]
    assert document["source"]["data"] == "a mouse" and document["citations"] == {"enabled": True}
    assert question["text"] == "Who?"


def test_refusal_is_reported():
    events = list(answer(fake_claude(stream_events("refusal"), []), "Who?", HITS))
    assert events[-1]["type"] == "error"
