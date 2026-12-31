"""Score retrieval against hand-labelled questions, and record each run in MLflow.

    python -m evals.run                            score the current index
    python -m evals.run --chunk-tokens 100 150 230 compare chunk sizes

hit@k   share of questions where a correct entry is among the first k passages
MRR     average of 1/rank of the first correct passage within the first 10
"""

import argparse
import json
from pathlib import Path
from typing import get_args

import chromadb

from evals import tracking
from rag import config, index
from rag.retrieve import Mode, Retriever

QUESTIONS = Path(__file__).with_name("questions.jsonl")
DEPTH = 10
CUTOFFS = (1, 3, 5, 8)


def first_correct_rank(hits, entries) -> int | None:
    return next((n for n, h in enumerate(hits, 1) if h.chunk.entry_id in entries), None)


def score(ranks: list[int | None]) -> dict[str, float]:
    metrics = {f"hit_at_{k}": sum(r is not None and r <= k for r in ranks) / len(ranks) for k in CUTOFFS}
    return metrics | {"mrr": sum(1 / r for r in ranks if r) / len(ranks)}


def chunk_size(text: str) -> int:
    size = int(text)
    if not 50 <= size <= 256:
        raise argparse.ArgumentTypeError("must be from 50 to 256, the embedding model's limit")
    return size


def evaluate(retriever: Retriever, args):
    raw = QUESTIONS.read_bytes()
    questions = [json.loads(line) for line in raw.splitlines()]
    built_with = retriever.collection.metadata
    if not built_with:
        raise SystemExit("This index is from an older version. Rebuild it: uv run python -m rag.index")

    print(f"\n{built_with['max_chunk_tokens']}-token chunks: {len(retriever.chunks)} chunks, {len(questions)} questions")
    print(f"{'mode':10}" + "".join(f"{f'hit@{k}':>8}" for k in CUTOFFS) + f"{'MRR':>8}")

    for mode in get_args(Mode):
        ranks = [
            first_correct_rank(retriever.search(q["question"], mode, DEPTH), q["entries"])
            for q in questions
        ]
        metrics = score(ranks)
        print(f"{mode:10}" + "".join(f"{value:8.2f}" for value in metrics.values()))
        if args.misses:
            for q, r in zip(questions, ranks, strict=True):
                if r is None or r > CUTOFFS[-1]:
                    print(f"    rank {r or '>10'}: {q['question']}  (wanted {q['entries']})")
        if args.track:
            params = {
                "mode": mode,
                **built_with,
                "chunks": len(retriever.chunks),
                "candidates": config.CANDIDATES,
                "rrf_k": config.RRF_K,
            }
            per_question = [
                {"question": q["question"], "wanted": ", ".join(q["entries"]), "rank": str(r or f">{DEPTH}")}
                for q, r in zip(questions, ranks, strict=True)
            ]
            tracking.log_run(params, metrics, per_question, raw, args.note)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--misses", action="store_true", help="list questions that miss the top 8")
    parser.add_argument(
        "--chunk-tokens", type=chunk_size, nargs="+", metavar="N",
        help="build and score a temporary index per size; the app's index is untouched",
    )
    parser.add_argument("--note", default="", help="why you ran this; shown in MLflow")
    parser.add_argument("--no-track", dest="track", action="store_false", help="don't record in MLflow")
    args = parser.parse_args()

    if args.track:
        tracking.connect()
    if args.chunk_tokens:
        db = chromadb.EphemeralClient(index.SETTINGS)
        for size in args.chunk_tokens:
            index.build(db, size)
            evaluate(Retriever(db), args)
    else:
        evaluate(Retriever(), args)
    if args.track:
        print("\nRecorded in MLflow. See README, \"Track experiments\", to open it.")


if __name__ == "__main__":
    main()
