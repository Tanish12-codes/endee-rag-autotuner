import csv
from pathlib import Path

import pytest

from endee_autotuner.chunking import Chunk
from endee_autotuner.documents import Document, load_documents
from endee_autotuner.ingest import chunk_corpus
from endee_autotuner.questions import Evidence, QuestionError, is_relevant, load_questions

ROOT = Path(__file__).parents[1]
DOCUMENT = Document(
    "rbi-1", "Limits", "RBI/1", "2025-05-09", "Payments", "https://example.test/1",
    "1. The limit is ₹5,000.\n2. Banks shall comply.\n3. Banks shall comply.",
)  # fmt: skip
COLUMNS = ["review", "id", "type", "question", "department", "year", "evidence", "document_id"]


def write(path: Path, *rows: list[str]) -> Path:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([*COLUMNS, "split"])
        writer.writerows([*row, "dev"] for row in rows)
    return path


def row(review: str = "ok", evidence: str = "The limit is ₹5,000.", id: str = "q1") -> list[str]:
    return [review, id, "lookup", "What is the limit?", "Payments", "2025", evidence, "rbi-1"]


def test_evidence_is_located_and_rows_with_one_id_are_merged(tmp_path: Path) -> None:
    path = write(tmp_path / "q.csv", row(), row(evidence="2. Banks shall comply."))
    (question,) = load_questions(path, [DOCUMENT])
    assert [DOCUMENT.text[e.start : e.end] for e in question.evidence] == [
        "The limit is ₹5,000.",
        "2. Banks shall comply.",
    ]
    assert question.filter == [{"department": {"$eq": "Payments"}}, {"year": {"$eq": 2025}}]


def test_dropped_rows_are_left_out(tmp_path: Path) -> None:
    path = write(tmp_path / "q.csv", row(), row(review="drop", id="q2", evidence="wrong"))
    assert [q.id for q in load_questions(path, [DOCUMENT])] == ["q1"]


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (row(review=""), "not reviewed yet"),
        (row(evidence="The limit is ₹9,000."), "appears 0 times"),
        (row(evidence="Banks shall comply."), "appears 2 times"),
    ],
)
def test_bad_rows_are_reported_with_their_line(
    tmp_path: Path, bad: list[str], message: str
) -> None:
    with pytest.raises(QuestionError, match=rf"row 2 \(q1\): .*{message}"):
        load_questions(write(tmp_path / "q.csv", bad), [DOCUMENT])


def test_relevance_survives_a_change_of_chunk_size() -> None:
    evidence = Evidence("rbi-1", 100, 200)

    def relevant(start: int, end: int) -> bool:
        return is_relevant(Chunk("c", DOCUMENT, start, end, None), evidence)

    assert relevant(0, 1000)  # a large chunk that holds the quote
    assert relevant(120, 160)  # a small chunk inside it
    assert not relevant(180, 1000)  # a neighbour that only touches it


def test_question_file_matches_the_corpus() -> None:
    documents = load_documents(ROOT / "data/corpus.jsonl")
    questions = load_questions(ROOT / "data/questions.csv", documents, require_review=False)
    chunks = chunk_corpus(documents)
    for question in questions:
        for evidence in question.evidence:
            assert any(is_relevant(c, evidence) for c in chunks), question.id

    def sources(split: str) -> set[str]:
        return {e.document_id for q in questions if q.split == split for e in q.evidence}

    assert not sources("dev") & sources("test"), "a circular is used in both dev and test"
