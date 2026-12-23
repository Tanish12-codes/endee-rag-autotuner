# Endee RAG autotuner

Finds the best [Endee](https://endee.io) retrieval configuration for a set of documents and
labelled questions, and backs it with measurements.

**Status:** in progress. Ingestion works. The evaluation questions are drafted and await manual
review. No benchmark results have been published yet.

**Known issue:** Endee's sparse search currently leaves out some matching documents, which affects
BM25 and hybrid results. See the
[reproduction and measurements](docs/endee-feedback.md#a-sparse-search-leaves-out-matching-documents).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a free database token from
[app.endee.io](https://app.endee.io).

```
uv sync
cp .env.example .env        # then add ENDEE_TOKEN
uv run endee-autotune smoke
uv run endee-autotune ingest
```

The smoke test creates a temporary five-object collection, checks dense search, BM25, fusion,
filtering and metadata, then deletes it. `ingest` splits the circulars into passages by clause,
embeds them on CPU and stores them in Endee. Running it again only adds what is missing.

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
