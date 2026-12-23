# Endee SDK and docs feedback

Problems found while building this project, with steps to reproduce. Checked on 23 December 2026
with `endee` 2.2.0, `endee-model` 0.1.0 and Python 3.11 on Windows.

The service items were observed on Endee Cloud, region `as1`. SDK items 1 to 6 were reproduced
locally, with a stub HTTP server standing in for Endee where a response was needed.

## Service

### A. Sparse search leaves out matching documents

**The most serious problem found.** Sparse search often omits documents that match the query,
including the best match. The scores of the documents it does return are correct.

Reproduce: `uv run python scripts/repro_sparse_recall.py`. It stores 50 random sparse vectors and
searches with a limit of 100, so every matching document should come back. Repeated runs gave the
same counts ([saved output](../results/sparse_recall_repro.json)):

| Query terms | Matching documents (20 queries) | Returned | Best match ranked first |
|---|---|---|---|
| 1 | 201 | 148 | 14/20 |
| 2 | 373 | 207 | 11/20 |
| 3 | 459 | 229 | 11/20 |
| 5 | 647 | 249 | 12/20 |

All 50 documents were stored, and no result had an unknown id or a wrong score.

Also observed on 949 real passages:

- Both `endee_bm25` and `default` are affected.
- Raising `limit` can make the first ten results worse. On 59 tuning questions, BM25 nDCG@10 fell
  from 0.289 at limit 10 to 0.224 at limit 100 ([results](../results/dev_sweep.json)).
- Effect on quality, on 39 test questions: BM25 nDCG@10 is 0.308 from Endee and 0.694 when computed
  exactly over the same passages ([results](../results/README.md)).
- Adding a filter lowered BM25 nDCG@10 from 0.439 to 0.303 on 12 questions, although the filter only
  removes passages that cannot be the answer.
- `ef_search`, sorted indices, small term ids, batch size and repeated upserts made no difference.

### B. Plan limits are missing from the docs

Going past these raises `ForbiddenException`, but the documented ranges do not mention plans.

| Setting | Documented range | Our database |
|---|---|---|
| `limit` per field | up to 4096 | up to 128 |
| `filter_boost_percentage` | 0 to 100 | not available |

## SDK

### 1. Rate-limit and quota messages are lost

A 429 response is retried three times (four requests, about 3 seconds) and then raises
`requests.exceptions.RetryError`, not an `EndeeException`. The server's message is not included, so
a caller cannot tell a short rate limit from an exhausted monthly quota. The same happens for 500,
502, 503 and 504.

Reproduce: point the client at a server that always answers
`429 {"error": "monthly query limit reached"}` and call `list_collections()`.

```
requests.exceptions.RetryError: ... (Caused by ResponseError('too many 429 error responses'))
```

Suggestion: build `Retry` with `raise_on_status=False`, so `raise_exception` sees the response, and
add a rate-limit exception. Avoid retrying when the monthly quota is used up.

### 2. Server error details are replaced with a generic message

For unlisted status codes and for 5xx codes that are not retried, `raise_exception` overwrites the
message it has just parsed.

| Response | Raised |
|---|---|
| `422 {"error": "bad dimension"}` | `APIException: Unknown Error. Please try again in sometime` |
| `501 {"error": "field type not enabled"}` | `ServerException: Server is busy. Please try again in sometime` |

Suggestion: append the server's message and status code.

### 3. HNSW parameter names disagree

The `create_collection` docstring names the parameters `M` and `ef_con`. The SDK's own
`CollectionFieldConfig(...).to_dict()` in `endee/schema.py` produces `m` and `ef_construct`.
`create_collection` passes dictionaries through unchecked, so a wrong name would not be caught by
the client.

### 4. `endee-model` writes download messages on every start

`SparseModel(...)` calls `nltk.download('punkt_tab')` without `quiet=True`, so each start prints
`[nltk_data] Downloading package punkt_tab ...` to stderr, even when the data is already present.
The `stopwords` download on the line above it is already quiet.

### 5. The two packages cannot be installed together on Python 3.14 from wheels

`endee` needs `numpy>=2.2.4` and `endee-model` needs `numpy<2.3`. That leaves numpy 2.2.4 to 2.2.6,
which have no Python 3.14 wheels.

```
echo "endee endee-model" | tr ' ' '\n' | \
  uv pip compile - --python-version 3.14 --only-binary :all:
```

Suggestion: relax the `endee-model` upper bound.

### 6. Freeing the client closes connections its collections still use

`Endee.__del__` closes the shared HTTP session, but a collection from `get_collection` keeps using
that session. If the client goes out of scope, the next request has to connect again:

```python
def open_collection():
    client = Endee(token=token)
    return client.get_collection("my_collection")  # client is freed on return
```

Against Endee Cloud, the next search then took about 300 to 800 ms, instead of about 10 ms.

Suggestion: have each collection keep a reference to its client.

## Docs

### 7. BM25 plan availability is unclear

The [pricing page](https://endee.io/pricing) lists "Hybrid Search" for Starter and
"Hybrid Search + BM25" for Pro and Scale. The
[BM25 guide](https://docs.endee.io/v2/endee-tools/sparse-vectors) does not mention a plan
requirement. Our cloud database accepted `endee_bm25`.

### 8. Two different BM25 model names

The BM25 guide uses `SparseModel(model_name="endee/bm25")`. The
[hybrid search tutorial](https://docs.endee.io/v2/tutorials/hybrid-search) uses
`SparseModel(model_name="endee_bm25")`, which is the name of the server's `sparse_model` setting.
The package does not validate the name, so both work.

### 9. Python version requirements differ

The [quick start](https://docs.endee.io/v2/quick-start/managed-cloud) says Python 3.9+, while the
metadata of both packages says `>=3.6`. numpy 2.2 itself requires Python 3.10 or newer.
