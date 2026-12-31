# Flowers for Algernon RAG

Ask questions about the story and get answers with citations to the exact passage.

RAG (retrieval-augmented generation) means: find the few passages relevant to a question,
then have a language model answer from those passages instead of from memory.

## Run it

You need [uv](https://docs.astral.sh/uv/), Node 20.19 or newer, and access to the Claude API.

```bash
cp /path/to/your/book.pdf data/book.pdf    # skip if it's already there
cp .env.example .env                       # then put your ANTHROPIC_API_KEY in it

uv run python -m rag.index                 # build the search index (downloads an 80 MB model once)
(cd web && npm install && npm run build)   # build the front end
uv run --env-file .env uvicorn rag.api:app # open http://127.0.0.1:8000
```

Instead of a key in `.env`, you can sign in and leave out `--env-file .env`:
`ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`

Without either, search still works and shows passages; only the written answer is missing.

While changing the front end, keep the server running and use `npm run dev` in `web/`.

## How it works

Read the files in this order. Each is one step.

| File | Step | Idea to learn |
|---|---|---|
| `rag/extract.py` | PDF to dated diary entries | Data cleaning decides the ceiling for everything after it |
| `rag/chunk.py` | Entries to passages of up to 230 tokens | Chunk along the document's own structure |
| `rag/index.py` | Passages to vectors in Chroma | Embeddings: similar meaning, nearby vectors |
| `rag/retrieve.py` | Question to the best 8 passages | Vector search, BM25, and merging the two |
| `rag/generate.py` | Passages to a cited answer | Grounding a model in evidence |
| `rag/api.py` | Streams it all to `web/` | Serving |
| `evals/run.py` | Scores retrieval | Measure before you change anything |
| `evals/tracking.py` | Records each run in MLflow | A score is only useful with the settings behind it |

Settings are in `rag/config.py`. After changing chunking or extraction, rebuild the index.

## Measure it

```bash
uv run python -m evals.run --misses
uv run pytest
```

Baseline on 36 hand-labelled questions:

| Search | hit@1 | hit@3 | hit@5 | hit@8 | MRR |
|---|---|---|---|---|---|
| Both | 0.50 | 0.69 | 0.81 | 0.81 | 0.62 |
| Meaning | 0.44 | 0.69 | 0.72 | 0.81 | 0.57 |
| Exact words | 0.44 | 0.61 | 0.78 | 0.86 | 0.58 |

hit@5 is the share of questions with a correct entry in the first 5 passages. MRR rewards
putting it nearer the top. With 36 questions, one question is worth about 0.03, so treat small
differences as noise. This scores search only, not the written answers.

## Track experiments

Every eval run is recorded in [MLflow](https://mlflow.org) with its settings, scores, git commit
and the rank of each question's correct passage. Add `--no-track` to skip that.

```bash
uv run python -m evals.run --note "why I ran this"
uv run python -m evals.run --chunk-tokens 80 160 256    # compare chunk sizes in temporary indexes
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db    # open http://127.0.0.1:5000
```

In MLflow, open the `retrieval` experiment and its **Training runs**. Tick several runs and choose
**Compare**, or filter with `params.mode = "both"`. Open a run's artifacts to see which questions it missed.

- Compare runs only if their `questions_hash` matches; otherwise they answered different questions.
- `uncommitted_changes: true` means the recorded commit alone won't reproduce the run.
- Records stay on your machine, in `mlflow.db` and `mlruns/`, which git ignores. Set
  `MLFLOW_TRACKING_URI` to use a shared server.

### First experiment: does chunk size matter?

Using both searches:

| Chunk tokens | Chunks | hit@1 | hit@5 | hit@8 | MRR |
|---|---|---|---|---|---|
| 80 | 299 | 0.47 | 0.81 | 0.92 | 0.61 |
| 120 | 194 | 0.53 | 0.81 | 0.86 | 0.63 |
| 160 | 147 | 0.53 | 0.81 | 0.83 | 0.64 |
| 200 | 117 | 0.53 | 0.78 | 0.83 | 0.65 |
| 230 (current) | 102 | 0.50 | 0.81 | 0.81 | 0.62 |
| 256 | 95 | 0.61 | 0.81 | 0.83 | 0.69 |

No clear winner: hit@5 barely moves, 80 is best on hit@8, and 256 is best on hit@1 and MRR. The
biggest gaps are four questions out of 36, and picking the best of six settings favours luck. So the
default stays at 230 until there are more questions.

## Known limits, and things to try

- **Charlie's spelling hurts search.** Some misses are in the early and late entries. Try embedding a
  spell-corrected copy of each passage while still showing the original.
- **Merging can bury a good result** that only one retriever found. Try a reranking model, or
  different weights in `fuse`.
- **Add questions before tuning.** Keep some aside that you never tune against, or you'll fit
  the test instead of improving the search.
- **Each question stands alone.** Follow-ups like "what happened next?" need the question
  rewritten with context before searching.
- **This story would fit in one prompt** (about 13,000 words). RAG pays off with bigger
  collections; comparing it with sending the whole story is a good experiment.
- A few scanning errors remain in the text.

## Next: MLOps

1. ~~**Experiment tracking**~~: done, see "Track experiments".
2. **Answer evaluation**: score whether answers are correct and supported by their passages.
3. **CI**: run tests on every push, and fail if retrieval drops below the baseline.
4. **Packaging**: Docker image, with the index as a versioned artifact.
5. **Monitoring**: log latency, token cost and retrieved passages; collect thumbs up and down.

The book is copyrighted. `data/` is ignored by git so it isn't published by accident; the app
is meant for personal use.
