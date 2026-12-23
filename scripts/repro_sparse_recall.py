"""Shows sparse search leaving out better matches: python scripts/repro_sparse_recall.py

Stores 50 random sparse vectors in a temporary collection using the "default" sparse mode,
which scores a plain dot product. Each search result is then compared with the exact answer.
The limit is higher than the number of documents, so every matching document should come back.
"""

import json
import random
import uuid
from pathlib import Path

from endee import Endee

from endee_autotuner.config import load_settings

DOCUMENTS, VOCABULARY, TERMS, QUERIES, LIMIT = 50, 100, 20, 20, 100
OUTPUT = Path("results/sparse_recall_repro.json")


def main() -> None:
    rng = random.Random(0)
    documents = {
        f"doc-{i}": {t: round(rng.uniform(0.5, 2), 3) for t in rng.sample(range(VOCABULARY), TERMS)}
        for i in range(DOCUMENTS)
    }
    client = Endee(token=load_settings().endee_token)
    name = f"repro_{uuid.uuid4().hex[:8]}"
    client.create_collection(
        name, fields=[{"name": "terms", "type": "sparse", "sparse_model": "default"}]
    )
    try:
        collection = client.get_collection(name)
        collection.upsert(
            [
                {"id": i, "fields": {"terms": {"indices": sorted(d), "values": _values(d)}}}
                for i, d in documents.items()
            ]
        )
        stored = len(collection.get_objects(list(documents)))
        summary = {}
        for query_terms in (1, 2, 3, 5):
            matching = returned = best_first = unknown = wrong_score = 0
            for _ in range(QUERIES):
                query = sorted(rng.sample(range(VOCABULARY), query_terms))
                scores = {i: sum(d.get(t, 0) for t in query) for i, d in documents.items()}
                exact = {i: s for i, s in scores.items() if s > 0}
                config = {
                    "query": {"indices": query, "values": [1.0] * query_terms},
                    "limit": LIMIT,
                }
                hits = collection.search(fields={"terms": config})["results"]["terms"]
                found = {h["id"]: h["similarity"] for h in hits}
                matching += len(exact)
                returned += len(exact.keys() & found.keys())
                unknown += len(found.keys() - documents.keys())
                wrong_score += sum(abs(exact.get(i, 0) - s) > 0.05 for i, s in found.items())
                best_first += (
                    bool(hits) and exact.get(hits[0]["id"], 0) >= max(exact.values()) - 0.05
                )
            summary[str(query_terms)] = {
                "matching_documents": matching,
                "returned": returned,
                "best_match_ranked_first": f"{best_first}/{QUERIES}",
                "unknown_ids": unknown,
                "wrong_scores": wrong_score,
            }
            print(f"{query_terms} query terms: {summary[str(query_terms)]}")
    finally:
        client.delete_collection(name)

    OUTPUT.parent.mkdir(exist_ok=True)
    report = {"documents_stored": stored, "limit": LIMIT, "by_query_terms": summary}
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


def _values(document: dict[int, float]) -> list[float]:
    return [document[t] for t in sorted(document)]


if __name__ == "__main__":
    main()
