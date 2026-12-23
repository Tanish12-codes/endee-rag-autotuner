# Endee RAG autotuner

Finds the best [Endee](https://endee.io) retrieval configuration for a set of documents and
labelled questions, and backs it with measurements.

![The demo app comparing search results before and after tuning](docs/demo.png)

## The problem

A RAG app can only answer well if the search step finds the right passage. Endee offers dense, BM25
and hybrid search, each with settings to choose, and the best choice depends on the documents.
Without measuring, there is no way to tell whether a change helped.

This project measures it. It takes documents and questions with known answers, compares the
configurations, and picks hybrid search only when its gain is larger than chance. The example uses
80 public Reserve Bank of India circulars, where a wrong passage means a wrong rule. A
[demo app](#demo) shows the results before and after tuning, and can write cited answers.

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
- **It is not better on every question.** Against the hybrid defaults, the recommendation ranked the
  right passages better on 26 test questions, the same on 9 and worse on 4.

These are small samples from one set of documents, so treat close scores as ties. The
[full results](results/README.md) include recall, intervals and a breakdown by question type.

## System design

```mermaid
flowchart TB
    A[RBI circulars, split by clause] --> B[Dense and BM25 vectors]
    B --> C[(Endee collection)]
    Q[Labelled questions] --> D[Search each field and save the ranked lists]
    C --> D
    D --> E[Fuse and score offline]
    E --> F[Recommended configuration]
    F --> G[Demo app]
    C --> G
```

- **Passages** follow the numbered clauses of each circular, so a result points to a specific rule.
- **Vectors** are made on CPU: `BAAI/bge-small-en-v1.5` for dense and Endee's BM25 model for sparse.
- **Ranked lists are saved**, so hundreds of fusion settings are scored without more queries.
- **Questions are split** into a tuning set and a test set, so the reported scores are for questions
  that tuning never saw.

## How Endee is used

Endee is the only vector database here, through its Python SDK
([store.py](src/endee_autotuner/store.py)).

| Endee feature | What it does in this project |
|---|---|
| Collection with two fields | Holds a 384-dimension dense vector (cosine, `int8`) and a BM25 sparse vector for each passage |
| Dense, sparse and hybrid search | The methods that are compared |
| `limit` and `ef_search` | Tuned for each field |
| Client-side `rerank` | Fuses the two ranked lists, with tuned weights and `rrf_k` |
| Filters | Restrict a search to a department and year |
| Metadata | Keeps the text, clause, circular number and link with each passage |

## How tuning works

1. `tune` searches each field with several `limit` and `ef_search` values, then scores every
   combination of those with fusion weights and `rrf_k` on the tuning questions.
2. It recommends the top score, unless a single-field search is as good within the noise.
3. `evaluate` scores that choice and Endee's defaults on the test questions. It refuses to run for a
   different choice later, because picking again after seeing the test results would bias them.

## Demo

Needs only Git and [uv](https://docs.astral.sh/uv/), with no tokens:

```
git clone https://github.com/Tanish12-codes/endee-rag-autotuner
cd endee-rag-autotuner
uv sync --extra demo
uv run streamlit run streamlit_app.py
```

Pick a test question to see both searches side by side. Each passage shows how far it moved, and the
ones labelled as correct are marked. You can also list only the questions the recommendation ranked
better, the same or worse. The app opens on the first question where the recommendation does better,
and the list holds all 39. Without a token the app replays the saved results. With an `ENDEE_TOKEN`,
and after `ingest`, you can also ask your own questions and filter by department and year.

With a `GROQ_API_KEY` in `.env` (free from [Groq](https://console.groq.com/keys)), the app can also
write a short answer that cites the passages it used, or says that they do not answer the question.
The quality of these answers has not been measured.

For your own questions, the app warns when the best passage is only loosely similar. The warning is
rough: with a cut-off chosen on the tuning questions, it caught 3 of 5 unanswerable test questions
and wrongly flagged 8 of 39 answerable ones. That is why it warns instead of refusing.

## Setup

To run searches on Endee yourself, get a free database token from
[app.endee.io](https://app.endee.io). Then, in the cloned folder:

```
uv sync --extra demo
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

## Data

`data/corpus.jsonl` holds the text of 80 public Reserve Bank of India circulars issued from 2021 to
2026, and `data/questions.csv` holds labelled questions about them. See
[data/README.md](data/README.md) for the source, terms, question types and review steps.

## Development

```
uv sync --extra demo
uv run pytest
uv run ruff check .
uv run mypy
```

Tests run the real Endee SDK against an in-memory server, so they need no token.

Problems found in the SDK and docs are listed in [docs/endee-feedback.md](docs/endee-feedback.md).
