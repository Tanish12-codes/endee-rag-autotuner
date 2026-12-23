"""Can the best dense score tell that nothing answers a question?

Run: python scripts/measure_not_found.py. Uses one Endee query per question.
"""

import json
from pathlib import Path

from endee_autotuner.answerability import choose_threshold, rates
from endee_autotuner.config import load_settings
from endee_autotuner.documents import load_documents
from endee_autotuner.embedding import DenseEncoder
from endee_autotuner.ingest import chunk_corpus, collection_name
from endee_autotuner.questions import load_questions
from endee_autotuner.store import EndeeStore

OUTPUT = Path("results/not_found.json")


def main() -> None:
    documents = load_documents(Path("data/corpus.jsonl"))
    questions = load_questions(Path("data/questions.csv"), documents)
    collection = EndeeStore(load_settings()).open(collection_name(chunk_corpus(documents)))
    encoder = DenseEncoder()
    scores: dict[tuple[str, bool], list[float]] = {}
    for q in questions:
        hits = collection.search(dense=encoder.query(q.text), limit=1, filter=q.filter).dense
        scores.setdefault((q.split, bool(q.evidence)), []).append(hits[0].score if hits else 0.0)

    threshold = choose_threshold(scores["dev", True], scores["dev", False])
    report = {
        "threshold": threshold,
        "chosen_on": "dev",
        **{s: rates(scores[s, True], scores[s, False], threshold) for s in ("dev", "test")},
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
