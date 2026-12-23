# Endee RAG autotuner

Finds the best [Endee](https://endee.io) retrieval configuration for a set of documents and
labelled questions, and backs it with measurements.

**Status:** in progress. The Endee client layer is in place and its smoke test
passes against Endee Cloud. No benchmark
results have been published yet.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a free database token from
[app.endee.io](https://app.endee.io).

```
uv sync
cp .env.example .env        # then add ENDEE_TOKEN
uv run endee-autotune smoke
```

The smoke test creates a temporary five-object collection, checks dense search, BM25, fusion,
filtering and metadata, then deletes it.

## Development

```
uv run pytest
uv run ruff check .
uv run mypy
```

Tests run the real Endee SDK against an in-memory server, so they need no token.

Problems found in the SDK and docs are listed in [docs/endee-feedback.md](docs/endee-feedback.md).
