# Endee RAG autotuner

Finds the best [Endee](https://endee.io) retrieval configuration for a set of documents and
labelled questions, and backs it with measurements.

**Status:** ingestion, evaluation and tuning work. A demo app is next.

## Result

**Use plain dense search with Endee's default settings.** Tuning compared 663 configurations on 59
questions, and none beat it by more than chance. On 39 separate test questions:

| | Recall@5 | nDCG@10 | p95 latency |
|---|---|---|---|
| **Dense, Endee defaults (recommended)** | 0.872 | 0.754 | 11.1 ms |
| Hybrid, Endee defaults | 0.795 | 0.577 | 10.7 ms |
| BM25, Endee defaults | 0.321 | 0.308 | 7.2 ms |

- **Hybrid's defaults hurt here.** Switching from them to dense gains 0.177 nDCG@10 (95% interval
  0.073 to 0.274).
- **The likely reason is a problem in Endee's sparse search,** which leaves out some matching
  documents ([reproduction](docs/endee-feedback.md#a-sparse-search-leaves-out-matching-documents)).
  BM25 computed locally over the same passages scores 0.694, against 0.308 from Endee.
- **Filters matter more than tuning.** On the 12 tuning questions that need one, filtering by
  department and year raised dense nDCG@10 from 0.709 to 0.897.

These are small samples from one set of documents, so treat close scores as ties. The
[full results](results/README.md) include recall, intervals and a breakdown by question type.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a free database token from
[app.endee.io](https://app.endee.io).

```
uv sync
cp .env.example .env        # then add ENDEE_TOKEN
uv run endee-autotune smoke
uv run endee-autotune ingest
uv run endee-autotune tune
uv run endee-autotune evaluate
```

The smoke test creates a temporary five-object collection, checks dense search, BM25, fusion,
filtering and metadata, then deletes it. `ingest` splits the circulars into passages by clause,
embeds them on CPU and stores them in Endee. Running it again only adds what is missing.

`tune` and `evaluate` work without a token, because the raw ranked lists are saved in `results/runs/`
and fusion is worked out offline. If the corpus or a question changes, they search Endee again for
what changed. They print the number of queries first and refuse to go over `--max-queries`.

## How tuning works

1. `tune` searches each field with several `limit` and `ef_search` values, then scores every
   combination of those with fusion weights and `rrf_k` on the tuning questions.
2. It recommends the top score, unless a single-field search is as good within the noise.
3. `evaluate` scores that choice and Endee's defaults on the test questions. It refuses to run for a
   different choice later, because picking again after seeing the test results would bias them.

## Data

`data/corpus.jsonl` holds the text of 80 public Reserve Bank of India circulars issued from 2021 to
2026, and `data/questions.csv` holds labelled questions about them. See
[data/README.md](data/README.md) for the source, terms, question types and review steps.

## Development

```
uv run pytest
uv run ruff check .
uv run mypy
```

Tests run the real Endee SDK against an in-memory server, so they need no token.

Problems found in the SDK and docs are listed in [docs/endee-feedback.md](docs/endee-feedback.md).
