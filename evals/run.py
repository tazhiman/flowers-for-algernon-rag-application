"""Score retrieval against hand-labelled questions. Run: python -m evals.run

hit@k   share of questions where a correct entry is among the first k passages
MRR     average of 1/rank of the first correct passage within the first 10
"""

import argparse
import json
from pathlib import Path
from typing import get_args

from rag.retrieve import Mode, Retriever

QUESTIONS = Path(__file__).with_name("questions.jsonl")
DEPTH = 10


def first_correct_rank(hits, entries) -> int | None:
    return next((n for n, h in enumerate(hits, 1) if h.chunk.entry_id in entries), None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--misses", action="store_true", help="list questions that miss the top 8")
    args = parser.parse_args()

    questions = [json.loads(line) for line in QUESTIONS.read_text().splitlines()]
    retriever = Retriever()
    print(f"{len(questions)} questions, {len(retriever.chunks)} chunks\n")
    print(f"{'mode':10}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'hit@8':>8}{'MRR':>8}")

    for mode in get_args(Mode):
        ranks = [
            first_correct_rank(retriever.search(q["question"], mode, DEPTH), q["entries"])
            for q in questions
        ]
        hit = [sum(r is not None and r <= k for r in ranks) / len(ranks) for k in (1, 3, 5, 8)]
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        print(f"{mode:10}" + "".join(f"{value:8.2f}" for value in [*hit, mrr]))
        if args.misses:
            for q, r in zip(questions, ranks, strict=True):
                if r is None or r > 8:
                    print(f"    rank {r or '>10'}: {q['question']}  (wanted {q['entries']})")


if __name__ == "__main__":
    main()
